#!/usr/bin/env python3
"""Run the CF-FSD Phase B1 validation and training stages on Kaggle."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import signal
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable

RUN_TAG = "default"
STAGES = ["env", "tests", "data", "smoke", "stress", "hang", "full"]
XGBOOST_PIN = "xgboost==3.1.2"

KAGGLE_INPUT_DIR = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
KAGGLE_WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
VALID_STAGES = ("env", "tests", "data", "smoke", "stress", "hang", "full")
MANDATORY_STAGES = {"env", "tests", "data", "smoke", "stress", "full"}
GATE_STAGES = {"env", "tests", "data", "smoke", "stress"}
STAGE_TIMEOUTS = {
    "env": 900,
    "tests": 900,
    "data": 900,
    "smoke": 600,
    "stress": 3600,
    "hang": 2400,
    "full": 14400,
}


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def discover_inputs(input_dir: Path, *, extract_dir: Path | None = None) -> tuple[Path, Path]:
    """Find the mounted code root and data-dataset root."""
    extract_dir = extract_dir or KAGGLE_WORKING_DIR / "_unzipped"

    def markers(roots: list[Path]) -> tuple[list[Path], list[Path]]:
        code = sorted(
            path for root in roots for path in root.glob("**/src/taxsyn_fl/__init__.py")
        )
        tables = sorted(
            path
            for root in roots
            for path in root.glob(
                "**/taxsyn_release_v21/shard=000/tables/flat_features.parquet"
            )
        )
        return code, tables

    roots = [input_dir]
    code_markers, table_markers = markers(roots)
    if not code_markers or not table_markers:
        for archive in sorted(input_dir.glob("**/*.zip")):
            target = extract_dir / archive.stem
            target_root = target.resolve()
            with zipfile.ZipFile(archive) as zipped:
                for member in zipped.infolist():
                    destination = (target / member.filename).resolve()
                    try:
                        destination.relative_to(target_root)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"zip member escapes extraction directory: {member.filename}"
                        ) from exc
                target.mkdir(parents=True, exist_ok=True)
                zipped.extractall(target)
        roots.append(extract_dir)
        code_markers, table_markers = markers(roots)
    if len(code_markers) != 1:
        raise RuntimeError(f"expected one code dataset, found {len(code_markers)}")
    if len(table_markers) != 1:
        raise RuntimeError(f"expected one Phase B1 data shard, found {len(table_markers)}")
    code_root = code_markers[0].parents[2]
    shard_root = table_markers[0].parents[1]
    candidates = [parent for parent in shard_root.parents if (parent / "DATA_SHA256.txt").is_file()]
    if not candidates:
        raise RuntimeError("DATA_SHA256.txt was not found above the Phase B1 shard")
    return code_root, candidates[0]


def verify_data_checksums(data_root: Path, checksum_file: Path | None = None) -> dict:
    """Verify the sha256sum-format manifest without leaving ``data_root``."""
    checksum_file = checksum_file or data_root / "DATA_SHA256.txt"
    checks: list[dict] = []
    errors: list[str] = []
    root = data_root.resolve()
    for line_number, raw in enumerate(checksum_file.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+[ *](.+)", raw)
        if not match:
            errors.append(f"line {line_number}: invalid sha256sum entry")
            continue
        expected, name = match.groups()
        name = name.replace("\\", "/")
        while name.startswith("./"):
            name = name[2:]
        if not name.startswith("taxsyn_release_v21/shard=000/"):
            errors.append(f"line {line_number}: entry is outside the allowed release shard: {name}")
            continue
        path = (root / name).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            errors.append(f"line {line_number}: path escapes data root: {name}")
            continue
        if not path.is_file():
            errors.append(f"missing: {name}")
            checks.append({"path": name, "status": "MISSING"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        status = "PASS" if digest.lower() == expected.lower() else "MISMATCH"
        checks.append({"path": name, "expected": expected.lower(), "actual": digest, "status": status})
        if status != "PASS":
            errors.append(f"sha256 mismatch: {name}")
    if not checks and not errors:
        errors.append("checksum manifest is empty")
    return {"status": "PASS" if not errors else "FAIL", "files": checks, "errors": errors}


def _run_logged(
    command: list[str],
    log: Path,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    log.parent.mkdir(parents=True, exist_ok=True)
    group_options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **group_options,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                check=False,
            )
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        output, _ = process.communicate()
        log.write_text(output + f"\nHARD TIMEOUT after {timeout}s\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 124, output)
    log.write_text(output, encoding="utf-8", errors="replace")
    return subprocess.CompletedProcess(command, process.returncode, output)


def _probe_script() -> str:
    return r'''
import importlib.metadata as metadata, json, multiprocessing, os, platform, sys
from pathlib import Path
import xgboost

def os_pretty():
    path = Path("/etc/os-release")
    if not path.exists(): return platform.system()
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("PRETTY_NAME="): return line.split("=", 1)[1].strip().strip('"')
    return platform.system()

def meminfo():
    values = {}
    path = Path("/proc/meminfo")
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable"}: values[key] = value.strip()
    return values

def version(name):
    try: return metadata.version(name)
    except metadata.PackageNotFoundError: return None

affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
value = {"linux_distro": os_pretty(), "kernel": platform.release(),
         "python_version": platform.python_version(), "executable": sys.executable,
         "xgboost_version": xgboost.__version__, "xgboost_build_info": xgboost.build_info(),
         "package_versions": {n: version(n) for n in
             ["pandas", "pyarrow", "numpy", "scikit-learn", "psutil"]},
         "cpu_count": os.cpu_count(), "sched_affinity_count": affinity,
         "memory": meminfo(), "multiprocessing_default_start_method": multiprocessing.get_start_method()}
Path(sys.argv[1]).write_text(json.dumps(value, indent=2, default=str))
'''


def _stage_env(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    install = _run_logged(
        [sys.executable, "-m", "pip", "install", "--no-deps", XGBOOST_PIN],
        log,
        timeout=timeout,
    )
    if install.returncode:
        return False, f"pip could not install {XGBOOST_PIN} (exit {install.returncode})"
    for package, module in (("psutil", "psutil"), ("pyyaml", "yaml")):
        check = subprocess.run(
            [sys.executable, "-c", f"import {module}"], capture_output=True, check=False
        )
        if check.returncode:
            extra = _run_logged(
                [sys.executable, "-m", "pip", "install", package], log, timeout=timeout
            )
            if extra.returncode:
                return False, f"pip could not install {package} (exit {extra.returncode})"
    probe = _run_logged(
        [sys.executable, "-c", _probe_script(), str(ctx["out"] / "environment.json")],
        log,
        timeout=timeout,
    )
    if probe.returncode:
        return False, f"environment probe exited {probe.returncode}"
    environment = json.loads((ctx["out"] / "environment.json").read_text(encoding="utf-8"))
    if environment["xgboost_version"] != "3.1.2":
        return False, f"xgboost version is {environment['xgboost_version']}, expected 3.1.2"
    if environment["xgboost_build_info"].get("USE_FEDERATED") is not True:
        return False, "xgboost build_info()['USE_FEDERATED'] is not True"
    return True, "xgboost 3.1.2 with USE_FEDERATED=True"


def _stage_tests(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ctx["code"] / "src")
    result = _run_logged(
        [sys.executable, "-m", "pytest", "-q", "tests"], log, cwd=ctx["code"], env=env, timeout=timeout
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    summary = next((line for line in reversed(lines) if "passed" in line or "failed" in line), "no pytest summary")
    return result.returncode == 0, summary


def _stage_data(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    report_path = ctx["out"] / "data_check.json"
    result = _run_logged(
        [
            sys.executable,
            str(Path(__file__)),
            "--_verify-data",
            str(ctx["data"]),
            str(report_path),
        ],
        log,
        timeout=timeout,
    )
    if not report_path.is_file():
        return False, f"checksum subprocess exited {result.returncode} without a report"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return report["status"] == "PASS", f"{len(report['files'])} checksum entries; {len(report['errors'])} errors"


def _python_stage(ctx: dict, log: Path, timeout: int, script: str, *args: str) -> tuple[bool, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ctx["code"] / "src")
    result = _run_logged(
        [sys.executable, str(ctx["code"] / script), *args],
        log,
        cwd=ctx["code"],
        env=env,
        timeout=timeout,
    )
    return result.returncode == 0, f"exit code {result.returncode}"


def _stage_smoke(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    return _python_stage(ctx, log, timeout, "kaggle_run/federated_checks.py", "smoke", "--out", str(ctx["out"] / "smoke"))


def _stage_stress(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    return _python_stage(ctx, log, timeout, "kaggle_run/federated_checks.py", "stress", "--out", str(ctx["out"] / "stress"))


def _stage_hang(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    return _python_stage(ctx, log, timeout, "kaggle_run/hang_check.py", "--out", str(ctx["out"] / "hang_check"))


REQUIRED_RUN_ARTIFACTS = [
    *(f"models/teacher_fold{i}.json" for i in range(5)),
    "teacher_scores.parquet", "pseudo_targets.parquet", "models/student.json",
    "test_predictions.parquet", "metrics.json", "run_config.yaml", "run_manifest.json",
    "environment.json", "validation_report.json", "logs",
]


def _copy_run_logs(run_dir: Path, logs_dir: Path) -> None:
    for source in run_dir.rglob("*.log"):
        relative = source.relative_to(run_dir)
        target = logs_dir / "run" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _stage_full(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    run_dir = ctx["out"] / "run"
    tables = ctx["data"] / "taxsyn_release_v21" / "shard=000" / "tables"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ctx["code"] / "src")
    env["TAXSYN_TABLES"] = str(tables)
    train = _run_logged(
        [sys.executable, "scripts/run_cf_fsd.py", "--config", "configs/b1_state5_standard.yaml", "--out", str(run_dir)],
        log, cwd=ctx["code"], env=env, timeout=timeout,
    )
    if train.returncode:
        _copy_run_logs(run_dir, ctx["out"] / "logs")
        return False, f"training exited {train.returncode}"
    import yaml

    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    shutil.copy2(ctx["out"] / "environment.json", run_dir / "environment.json")
    validate_log = ctx["out"] / "logs" / "validation.log"
    validation = _run_logged(
        [sys.executable, "tools/validate_outputs.py", "--run-dir", str(run_dir), "--tables", str(tables)],
        validate_log, cwd=ctx["code"], env=env, timeout=min(timeout, 1800),
    )
    _copy_run_logs(run_dir, ctx["out"] / "logs")
    if validation.returncode:
        return False, f"output validation exited {validation.returncode}"
    missing = [name for name in REQUIRED_RUN_ARTIFACTS if not (run_dir / name).exists()]
    if missing:
        return False, "missing required artifacts: " + ", ".join(missing)
    return True, "training and output validation passed"


STAGE_RUNNERS: dict[str, Callable[[dict, Path, int], tuple[bool, str]]] = {
    "env": _stage_env, "tests": _stage_tests, "data": _stage_data,
    "smoke": _stage_smoke, "stress": _stage_stress, "hang": _stage_hang, "full": _stage_full,
}


def orchestrate(
    stages: list[str],
    out: Path,
    context: dict,
    runner: Callable[[str, dict, Path, int], tuple[bool, str]] | None = None,
) -> tuple[list[dict], int]:
    """Run stages in order, persisting status after every decision."""
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    records: list[dict] = []
    gated = False
    runner = runner or (lambda name, ctx, log, timeout: STAGE_RUNNERS[name](ctx, log, timeout))
    for stage in stages:
        started = time.monotonic()
        if gated:
            record = {"stage": stage, "status": "SKIPPED", "seconds": 0.0, "detail": "blocked by an earlier gate failure"}
        else:
            try:
                passed, detail = runner(stage, context, logs / f"{stage}.log", STAGE_TIMEOUTS[stage])
                status = "PASS" if passed else "FAIL"
            except Exception as exc:  # noqa: BLE001 - stage failures must be recorded
                status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
            record = {"stage": stage, "status": status, "seconds": round(time.monotonic() - started, 3), "detail": detail}
            if status == "FAIL" and stage in GATE_STAGES:
                gated = True
        records.append(record)
        _json_write(out / "stage_status.json", records)
    failed = [r["stage"] for r in records if r["status"] == "FAIL" and r["stage"] in MANDATORY_STAGES]
    summary = {"run_tag": RUN_TAG, "status": "FAIL" if failed else "PASS", "failed_mandatory": failed, "stages": records}
    _json_write(out / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))
    return records, int(bool(failed))


def main() -> int:
    unknown = [stage for stage in STAGES if stage not in VALID_STAGES]
    if unknown:
        raise SystemExit(f"invalid configured stages: {unknown}")
    out = KAGGLE_WORKING_DIR / f"b1_{RUN_TAG}"
    try:
        source_code, data_root = discover_inputs(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        code = KAGGLE_WORKING_DIR / "code"
        if code.exists():
            shutil.rmtree(code)
        shutil.copytree(source_code, code)
        context = {"out": out, "code": code, "data": data_root}
        return orchestrate(STAGES, out, context)[1]
    except Exception as exc:  # discovery/copy failure still leaves a loud record
        out.mkdir(parents=True, exist_ok=True)
        detail = f"{type(exc).__name__}: {exc}"
        records = [{"stage": stage, "status": "FAIL" if i == 0 else "SKIPPED", "seconds": 0.0, "detail": detail if i == 0 else "startup failed"} for i, stage in enumerate(STAGES)]
        _json_write(out / "stage_status.json", records)
        summary = {"run_tag": RUN_TAG, "status": "FAIL", "failed_mandatory": [STAGES[0]] if STAGES else [], "stages": records}
        _json_write(out / "SUMMARY.json", summary)
        print(json.dumps(summary, indent=2))
        return 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--_verify-data":
        _report = verify_data_checksums(Path(sys.argv[2]))
        _json_write(Path(sys.argv[3]), _report)
        print(json.dumps(_report, indent=2))
        raise SystemExit(0 if _report["status"] == "PASS" else 1)
    raise SystemExit(main())
