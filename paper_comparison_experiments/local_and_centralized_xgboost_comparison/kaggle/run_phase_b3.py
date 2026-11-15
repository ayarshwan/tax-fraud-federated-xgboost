#!/usr/bin/env python3
"""Run Phase B3 local and centralized XGBoost references on Kaggle."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Callable


RUN_TAG = "default"
STAGES = ["env", "tests", "data", "contract", "full"]
XGBOOST_PIN = "xgboost==3.1.2"

KAGGLE_INPUT_DIR = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
KAGGLE_WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
VALID_STAGES = ("env", "tests", "data", "contract", "full")
MANDATORY_STAGES = set(VALID_STAGES)
GATE_STAGES = {"env", "tests", "data", "contract"}
STAGE_TIMEOUTS = {
    "env": 900,
    "tests": 1200,
    "data": 900,
    "contract": 1800,
    "full": 14400,
}


def _safe_extract_archives(input_dir: Path, extract_dir: Path) -> None:
    """Extract mounted zip datasets with the frozen B2 traversal guard."""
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


def locate_b2_runner(input_dir: Path, *, extract_dir: Path | None = None) -> Path:
    """Locate the frozen Phase B2 runner, extracting zip datasets if needed."""
    extract_dir = extract_dir or KAGGLE_WORKING_DIR / "_unzipped"
    matches = sorted(
        input_dir.glob("**/phase_b2_direct_fedxgb/kaggle/run_phase_b2.py")
    )
    if not matches:
        _safe_extract_archives(input_dir, extract_dir)
        matches = sorted(
            extract_dir.glob("**/phase_b2_direct_fedxgb/kaggle/run_phase_b2.py")
        )
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen run_phase_b2.py, found {len(matches)}")
    return matches[0]


def load_b2_runner(path: Path):
    spec = importlib.util.spec_from_file_location("_frozen_phase_b2_runner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen B2 runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.XGBOOST_PIN != XGBOOST_PIN:
        raise RuntimeError(
            f"B3 XGBoost pin {XGBOOST_PIN!r} differs from frozen B2 "
            f"{module.XGBOOST_PIN!r}"
        )
    return module


def _python_env(ctx: dict) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(ctx["code"] / "src"),
            str(ctx["code"] / "phase_b2_direct_fedxgb"),
            str(ctx["code"] / "phase_b3_local_centralized_xgb"),
        ]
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
        passed, detail = ctx["rb2"].verify_code_identity(
            ctx["code"], ctx["out"] / "code_identity.json"
        )
        if not passed:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(detail + "\n", encoding="utf-8")
            return False, "code identity failed: " + detail
    return ctx["rb1"]._stage_env(ctx, log, timeout)


def _stage_tests(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    env = _python_env(ctx)
    invocations = (
        ("core", "tests", "tests_core.log"),
        ("b2", "phase_b2_direct_fedxgb/tests", "tests_b2.log"),
        ("b3", "phase_b3_local_centralized_xgb/tests", "tests_b3.log"),
    )
    results = []
    details = []
    for label, test_path, log_name in invocations:
        result = ctx["rb1"]._run_logged(
            [sys.executable, "-m", "pytest", "-q", test_path],
            log.with_name(log_name),
            cwd=ctx["code"],
            env=env,
            timeout=timeout,
        )
        results.append(result)
        details.append(f"{label}: {_pytest_summary(result.stdout)}")
    detail = "; ".join(details)
    log.write_text(detail + "\n", encoding="utf-8")
    return all(result.returncode == 0 for result in results), detail


def _stage_data(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    return ctx["rb1"]._stage_data(ctx, log, timeout)


def _stage_contract(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    result = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "phase_b3_local_centralized_xgb/kaggle/preflight_contract.py",
            "--config",
            "phase_b3_local_centralized_xgb/configs/"
            "b3_local_central_state5_standard.yaml",
            "--out",
            str(ctx["out"] / "contract_check.json"),
        ],
        log,
        cwd=ctx["code"],
        env=_python_env(ctx),
        timeout=timeout,
    )
    return result.returncode == 0, f"preflight exited {result.returncode}"


REQUIRED_RUN_ARTIFACTS = [
    *(f"models/local_{state}.json" for state in ("CA", "FL", "IL", "NY", "TX")),
    "models/centralized.json",
    "local_scores_test.parquet",
    "centralized_test_predictions.parquet",
    "training_rows.parquet",
    "training_summary.json",
    "metrics.json",
    "data_contract.json",
    "run_config.yaml",
    "run_manifest.json",
    "environment.json",
    "code_identity.json",
    "validation_report.json",
]


def _copy_run_logs(run_dir: Path, logs_dir: Path) -> None:
    if not run_dir.exists():
        return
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
            "phase_b3_local_centralized_xgb/run_b3.py",
            "--config",
            "phase_b3_local_centralized_xgb/configs/"
            "b3_local_central_state5_standard.yaml",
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
    validation = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "phase_b3_local_centralized_xgb/validate_b3.py",
            "--run-dir",
            str(run_dir),
            "--tables",
            env["TAXSYN_TABLES"],
            "--retrain",
        ],
        ctx["out"] / "logs" / "validation.log",
        cwd=ctx["code"],
        env=env,
        timeout=min(timeout, 3600),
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
    "full": _stage_full,
}


def orchestrate(
    stages: list[str],
    out: Path,
    context: dict,
    runner: Callable[[str, dict, Path, int], tuple[bool, str]] | None = None,
) -> tuple[list[dict], int]:
    """Run ordered stages, persisting every pass/fail/skip decision."""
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


def main() -> int:
    unknown = [stage for stage in STAGES if stage not in VALID_STAGES]
    if unknown or not STAGES or not _ordered_stages(STAGES):
        raise SystemExit(
            f"configured stages must be an ordered subset of {VALID_STAGES}: {STAGES}"
        )
    out = KAGGLE_WORKING_DIR / f"b3_{RUN_TAG}"
    rb1 = None
    try:
        b2_path = locate_b2_runner(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        rb2 = load_b2_runner(b2_path)
        b1_path = rb2.locate_b1_runner(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        rb1 = rb2.load_b1_runner(b1_path)
        source_code, data_root = rb1.discover_inputs(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        code = KAGGLE_WORKING_DIR / "code"
        rb2._safe_replace_code(source_code, code, KAGGLE_WORKING_DIR)
        identity_passed, identity_detail = rb2.verify_code_identity(
            code, out / "code_identity.json"
        )
        if not identity_passed:
            raise RuntimeError("code identity failed: " + identity_detail)
        context = {
            "out": out,
            "code": code,
            "data": data_root,
            "rb1": rb1,
            "rb2": rb2,
            "identity_verified": True,
        }
        return orchestrate(STAGES, out, context)[1]
    except Exception as exc:  # startup failures still receive B2-compatible status files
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
