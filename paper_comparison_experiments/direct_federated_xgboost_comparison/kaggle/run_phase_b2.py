#!/usr/bin/env python3
"""Run Phase B2 Direct federated-XGBoost on Kaggle."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable


RUN_TAG = "default"
STAGES = ["env", "tests", "data", "contract", "smoke", "full"]
XGBOOST_PIN = "xgboost==3.1.2"

KAGGLE_INPUT_DIR = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
KAGGLE_WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
VALID_STAGES = ("env", "tests", "data", "contract", "smoke", "full")
MANDATORY_STAGES = set(VALID_STAGES)
GATE_STAGES = {"env", "tests", "data", "contract", "smoke"}
STAGE_TIMEOUTS = {
    "env": 900,
    "tests": 1200,
    "data": 900,
    "contract": 1800,
    "smoke": 600,
    "full": 14400,
}
GENERATED_IDENTITY_FILES = {
    "CODE_SHA256.txt",
    "CODE_IDENTITY.json",
    "dataset-metadata.json",
}


def _safe_extract_archives(input_dir: Path, extract_dir: Path) -> None:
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


def locate_b1_runner(input_dir: Path, *, extract_dir: Path | None = None) -> Path:
    """Locate the frozen B1 runner, extracting mounted zip datasets if needed."""
    extract_dir = extract_dir or KAGGLE_WORKING_DIR / "_unzipped"
    matches = sorted(input_dir.glob("**/kaggle_run/run_phase_b1.py"))
    if not matches:
        _safe_extract_archives(input_dir, extract_dir)
        matches = sorted(extract_dir.glob("**/kaggle_run/run_phase_b1.py"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen run_phase_b1.py, found {len(matches)}")
    return matches[0]


def load_b1_runner(path: Path):
    spec = importlib.util.spec_from_file_location("_frozen_phase_b1_runner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen B1 runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.XGBOOST_PIN != XGBOOST_PIN:
        raise RuntimeError(
            f"B2 XGBoost pin {XGBOOST_PIN!r} differs from frozen B1 {module.XGBOOST_PIN!r}"
        )
    return module


def _parse_checksum_manifest(path: Path) -> tuple[dict[str, str], list[str]]:
    entries: dict[str, str] = {}
    errors: list[str] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+[ *](.+)", raw)
        if not match:
            errors.append(f"line {line_number}: invalid sha256sum entry")
            continue
        digest, name = match.groups()
        name = name.replace("\\", "/")
        while name.startswith("./"):
            name = name[2:]
        pure = Path(name)
        if pure.is_absolute() or ".." in pure.parts or name in entries:
            errors.append(f"line {line_number}: unsafe or duplicate path: {name}")
            continue
        if name in GENERATED_IDENTITY_FILES:
            errors.append(f"line {line_number}: generated file must not be covered: {name}")
            continue
        entries[name] = digest.lower()
    if not entries:
        errors.append("checksum manifest is empty")
    return entries, errors


def verify_code_identity(code: Path, out_file: Path) -> tuple[bool, str]:
    """Verify source inventory and hashes and persist the enriched identity record."""
    identity_path = code / "CODE_IDENTITY.json"
    checksum_path = code / "CODE_SHA256.txt"
    report: dict = {}
    errors: list[str] = []
    try:
        loaded = json.loads(identity_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("identity is not a JSON object")
        report.update(loaded)
    except Exception as exc:  # noqa: BLE001 - identity failure belongs in the report
        errors.append(f"CODE_IDENTITY.json: {type(exc).__name__}: {exc}")
    try:
        manifest_digest = hashlib.sha256(checksum_path.read_bytes()).hexdigest()
        expected, parse_errors = _parse_checksum_manifest(checksum_path)
        errors.extend(parse_errors)
    except Exception as exc:  # noqa: BLE001 - identity failure belongs in the report
        manifest_digest, expected = "", {}
        errors.append(f"CODE_SHA256.txt: {type(exc).__name__}: {exc}")

    actual: dict[str, str] = {}
    for path in code.rglob("*"):
        if path.is_file():
            name = path.relative_to(code).as_posix()
            if name not in GENERATED_IDENTITY_FILES:
                actual[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in sorted(set(expected) - set(actual)):
        errors.append(f"missing: {name}")
    for name in sorted(set(actual) - set(expected)):
        errors.append(f"unlisted: {name}")
    for name in sorted(set(expected) & set(actual)):
        if expected[name] != actual[name]:
            errors.append(f"sha256 mismatch: {name}")
    computed_text = "".join(f"{actual[name]} *./{name}\n" for name in sorted(actual))
    computed_digest = hashlib.sha256(computed_text.encode("utf-8")).hexdigest()
    if report.get("code_sha256_digest") != manifest_digest:
        errors.append("CODE_IDENTITY.json code_sha256_digest does not match CODE_SHA256.txt")
    if len(actual) != report.get("file_count"):
        errors.append(
            f"CODE_IDENTITY.json file_count {report.get('file_count')!r} != {len(actual)}"
        )
    report.update(
        {
            "code_sha256_file_sha256": manifest_digest,
            "computed_code_sha256_digest": computed_digest,
            "checksum_passed": not errors and computed_digest == manifest_digest,
            "errors": errors,
        }
    )
    if computed_digest != manifest_digest and not errors:
        errors.append("freshly computed code manifest digest does not match CODE_SHA256.txt")
        report["checksum_passed"] = False
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    passed = not errors and computed_digest == manifest_digest
    return passed, f"{len(actual)} files verified" if passed else "; ".join(errors)


def _python_env(ctx: dict) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ctx["code"] / "src"), str(ctx["code"] / "phase_b2_direct_fedxgb")]
    )
    env["TAXSYN_TABLES"] = str(
        ctx["data"] / "taxsyn_release_v21" / "shard=000" / "tables"
    )
    return env


def _pytest_summary(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return next(
        (line for line in reversed(lines) if "passed" in line or "failed" in line),
        "no pytest summary",
    )


def _stage_env(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    if not ctx.get("identity_verified", False):
        passed, detail = verify_code_identity(
            ctx["code"], ctx["out"] / "code_identity.json"
        )
        if not passed:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(detail + "\n", encoding="utf-8")
            return False, "code identity failed: " + detail
    return ctx["rb1"]._stage_env(ctx, log, timeout)


def _stage_tests(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    env = _python_env(ctx)
    core = ctx["rb1"]._run_logged(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        log.with_name("tests_core.log"),
        cwd=ctx["code"],
        env=env,
        timeout=timeout,
    )
    b2 = ctx["rb1"]._run_logged(
        [sys.executable, "-m", "pytest", "-q", "phase_b2_direct_fedxgb/tests"],
        log.with_name("tests_b2.log"),
        cwd=ctx["code"],
        env=env,
        timeout=timeout,
    )
    details = f"core: {_pytest_summary(core.stdout)}; b2: {_pytest_summary(b2.stdout)}"
    log.write_text(details + "\n", encoding="utf-8")
    return core.returncode == 0 and b2.returncode == 0, details


def _stage_data(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    return ctx["rb1"]._stage_data(ctx, log, timeout)


def _stage_contract(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    result = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "phase_b2_direct_fedxgb/kaggle/preflight_contract.py",
            "--config",
            "phase_b2_direct_fedxgb/configs/b2_direct_state5_standard.yaml",
            "--out",
            str(ctx["out"] / "contract_check.json"),
        ],
        log,
        cwd=ctx["code"],
        env=_python_env(ctx),
        timeout=timeout,
    )
    return result.returncode == 0, f"preflight exited {result.returncode}"


def _stage_smoke(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    result = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "kaggle_run/federated_checks.py",
            "smoke",
            "--out",
            str(ctx["out"] / "smoke"),
        ],
        log,
        cwd=ctx["code"],
        env=_python_env(ctx),
        timeout=timeout,
    )
    return result.returncode == 0, f"smoke exited {result.returncode}"


REQUIRED_RUN_ARTIFACTS = [
    "models/direct.json",
    "test_predictions.parquet",
    "direct_training_rows.parquet",
    "metrics.json",
    "direct_training.json",
    "data_contract.json",
    "run_config.yaml",
    "run_manifest.json",
    "environment.json",
    "code_identity.json",
    "validation_report.json",
    "logs",
]


def _copy_run_logs(run_dir: Path, logs_dir: Path) -> None:
    for source in run_dir.rglob("*.log"):
        relative = source.relative_to(run_dir)
        target = logs_dir / "run" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _stage_full(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    run_dir = ctx["out"] / "run"
    env = _python_env(ctx)
    train = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "phase_b2_direct_fedxgb/run_direct.py",
            "--config",
            "phase_b2_direct_fedxgb/configs/b2_direct_state5_standard.yaml",
            "--out",
            str(run_dir),
        ],
        log,
        cwd=ctx["code"],
        env=env,
        timeout=timeout,
    )
    if train.returncode:
        _copy_run_logs(run_dir, ctx["out"] / "logs")
        return False, f"training exited {train.returncode}"

    import yaml

    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    (run_dir / "run_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    shutil.copy2(ctx["out"] / "environment.json", run_dir / "environment.json")
    shutil.copy2(ctx["out"] / "code_identity.json", run_dir / "code_identity.json")
    tables = env["TAXSYN_TABLES"]
    validation = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "phase_b2_direct_fedxgb/validate_direct.py",
            "--run-dir",
            str(run_dir),
            "--tables",
            tables,
        ],
        ctx["out"] / "logs" / "validation.log",
        cwd=ctx["code"],
        env=env,
        timeout=min(timeout, 1800),
    )
    _copy_run_logs(run_dir, ctx["out"] / "logs")
    if validation.returncode:
        return False, f"output validation exited {validation.returncode}"
    missing = [name for name in REQUIRED_RUN_ARTIFACTS if not (run_dir / name).exists()]
    if missing:
        return False, "missing required artifacts: " + ", ".join(missing)
    return True, "training and output validation passed"


STAGE_RUNNERS: dict[str, Callable[[dict, Path, int], tuple[bool, str]]] = {
    "env": _stage_env,
    "tests": _stage_tests,
    "data": _stage_data,
    "contract": _stage_contract,
    "smoke": _stage_smoke,
    "full": _stage_full,
}


def orchestrate(
    stages: list[str],
    out: Path,
    context: dict,
    runner: Callable[[str, dict, Path, int], tuple[bool, str]] | None = None,
) -> tuple[list[dict], int]:
    """Run ordered stages, writing status after every pass/fail/skip decision."""
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    records: list[dict] = []
    gated = False
    runner = runner or (
        lambda name, ctx, stage_log, timeout: STAGE_RUNNERS[name](
            ctx, stage_log, timeout
        )
    )
    json_write = context.get("json_write") or context.get("rb1")._json_write
    for stage in stages:
        started = time.monotonic()
        if gated:
            record = {
                "stage": stage,
                "status": "SKIPPED",
                "seconds": 0.0,
                "detail": "blocked by an earlier gate failure",
            }
        else:
            try:
                passed, detail = runner(
                    stage, context, logs / f"{stage}.log", STAGE_TIMEOUTS[stage]
                )
                status = "PASS" if passed else "FAIL"
            except Exception as exc:  # noqa: BLE001 - stage errors must be persisted
                status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
            record = {
                "stage": stage,
                "status": status,
                "seconds": round(time.monotonic() - started, 3),
                "detail": detail,
            }
            if status == "FAIL" and stage in GATE_STAGES:
                gated = True
        records.append(record)
        json_write(out / "stage_status.json", records)
    failed = [
        item["stage"]
        for item in records
        if item["status"] == "FAIL" and item["stage"] in MANDATORY_STAGES
    ]
    summary = {
        "run_tag": RUN_TAG,
        "status": "FAIL" if failed else "PASS",
        "failed_mandatory": failed,
        "stages": records,
    }
    json_write(out / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))
    return records, int(bool(failed))


def _ordered_stages(stages: list[str]) -> bool:
    return stages == [stage for stage in VALID_STAGES if stage in stages]


def _safe_replace_code(source: Path, target: Path, working: Path) -> None:
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(working.resolve())
    except ValueError as exc:
        raise RuntimeError(f"code copy target escapes working directory: {target}") from exc
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)


def main() -> int:
    unknown = [stage for stage in STAGES if stage not in VALID_STAGES]
    if unknown or not STAGES or not _ordered_stages(STAGES):
        raise SystemExit(
            f"configured stages must be an ordered subset of {VALID_STAGES}: {STAGES}"
        )
    out = KAGGLE_WORKING_DIR / f"b2_{RUN_TAG}"
    rb1 = None
    try:
        b1_path = locate_b1_runner(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        rb1 = load_b1_runner(b1_path)
        source_code, data_root = rb1.discover_inputs(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        code = KAGGLE_WORKING_DIR / "code"
        _safe_replace_code(source_code, code, KAGGLE_WORKING_DIR)
        identity_passed, identity_detail = verify_code_identity(
            code, out / "code_identity.json"
        )
        if not identity_passed:
            raise RuntimeError("code identity failed: " + identity_detail)
        context = {
            "out": out,
            "code": code,
            "data": data_root,
            "rb1": rb1,
            "identity_verified": True,
        }
        return orchestrate(STAGES, out, context)[1]
    except Exception as exc:  # startup failures still receive B1-compatible status files
        out.mkdir(parents=True, exist_ok=True)
        detail = f"{type(exc).__name__}: {exc}"
        records = [
            {
                "stage": stage,
                "status": "FAIL" if index == 0 else "SKIPPED",
                "seconds": 0.0,
                "detail": detail if index == 0 else "startup failed",
            }
            for index, stage in enumerate(STAGES)
        ]
        write = rb1._json_write if rb1 is not None else _fallback_json_write
        write(out / "stage_status.json", records)
        summary = {
            "run_tag": RUN_TAG,
            "status": "FAIL",
            "failed_mandatory": [STAGES[0]],
            "stages": records,
        }
        write(out / "SUMMARY.json", summary)
        print(json.dumps(summary, indent=2))
        return 1


def _fallback_json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
