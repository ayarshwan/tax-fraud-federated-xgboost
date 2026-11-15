#!/usr/bin/env python3
"""Run the Phase B3.6 fold-seed sensitivity experiment on Kaggle."""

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
STAGES = ["env", "tests", "data", "contract", "smoke", "folds"]
FOLD_SEEDS = [20260819, 20260820, 20260821, 20260822, 20260823]

XGBOOST_PIN = "xgboost==3.1.2"
PREDECLARED_FOLD_SEEDS = (20260819, 20260820, 20260821, 20260822, 20260823)
KAGGLE_INPUT_DIR = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
KAGGLE_WORKING_DIR = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
VALID_STAGES = ("env", "tests", "data", "contract", "smoke", "folds")
MANDATORY_STAGES = set(VALID_STAGES)
GATE_STAGES = {"env", "tests", "data", "contract", "smoke"}
STAGE_TIMEOUTS = {
    "env": 900,
    "tests": 1200,
    "data": 900,
    "contract": 1800,
    "smoke": 600,
    "folds": 10800 * len(PREDECLARED_FOLD_SEEDS),
}
FOLD_SEED_TIMEOUT = 10800


def _safe_extract_archives(input_dir: Path, extract_dir: Path) -> None:
    """Extract mounted zip datasets with the frozen runners' traversal guard."""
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


def locate_b3_runner(input_dir: Path, *, extract_dir: Path | None = None) -> Path:
    """Locate the frozen Phase B3 runner, extracting zip datasets if needed."""
    extract_dir = extract_dir or KAGGLE_WORKING_DIR / "_unzipped"
    matches = sorted(
        input_dir.glob("**/phase_b3_local_centralized_xgb/kaggle/run_phase_b3.py")
    )
    if not matches:
        _safe_extract_archives(input_dir, extract_dir)
        matches = sorted(
            extract_dir.glob(
                "**/phase_b3_local_centralized_xgb/kaggle/run_phase_b3.py"
            )
        )
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen run_phase_b3.py, found {len(matches)}")
    return matches[0]


def load_b3_runner(path: Path):
    spec = importlib.util.spec_from_file_location("_frozen_phase_b3_runner", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen B3 runner: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.XGBOOST_PIN != XGBOOST_PIN:
        raise RuntimeError(
            f"B3.6 XGBoost pin {XGBOOST_PIN!r} differs from frozen B3 "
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
            str(ctx["code"] / "phase_b35_multiseed_xgb"),
            str(ctx["code"] / "phase_b36_fold_sensitivity"),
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
    return ctx["rb3"]._stage_env(ctx, log, timeout)


def _stage_tests(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    result = ctx["rb1"]._run_logged(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "phase_b36_fold_sensitivity/tests",
        ],
        log,
        cwd=ctx["code"],
        env=_python_env(ctx),
        timeout=timeout,
    )
    return result.returncode == 0, _pytest_summary(result.stdout)


def _stage_data(ctx: dict, log: Path, timeout: int) -> tuple[bool, str]:
    return ctx["rb3"]._stage_data(ctx, log, timeout)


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


def _copy_fold_identity(ctx: dict, fold_dir: Path) -> None:
    fold_dir.mkdir(parents=True, exist_ok=True)
    for name in ("environment.json", "code_identity.json"):
        shutil.copy2(ctx["out"] / name, fold_dir / name)


def _stage_folds(ctx: dict, log: Path, _timeout: int) -> tuple[bool, str]:
    """Run every selected fold seed and persist progress after each attempt."""
    statuses: list[dict] = []
    log.parent.mkdir(parents=True, exist_ok=True)
    json_write = ctx.get("json_write") or ctx["rb1"]._json_write
    tables = _python_env(ctx)["TAXSYN_TABLES"]
    for fold_seed in ctx.get("fold_seeds", FOLD_SEEDS):
        started = time.monotonic()
        fold_dir = ctx["out"] / f"fold_seed_{fold_seed}"
        fold_log = ctx["out"] / "logs" / f"fold_seed_{fold_seed}.log"
        returncode = None
        detail = ""
        try:
            result = ctx["rb1"]._run_logged(
                [
                    sys.executable,
                    "phase_b36_fold_sensitivity/run_fold_seed.py",
                    "--fold-seed",
                    str(fold_seed),
                    "--out",
                    str(fold_dir),
                    "--tables",
                    tables,
                    "--b36-config",
                    "phase_b36_fold_sensitivity/configs/b36_fold_seeds.yaml",
                ],
                fold_log,
                cwd=ctx["code"],
                env=_python_env(ctx),
                timeout=FOLD_SEED_TIMEOUT,
            )
            returncode = result.returncode
            status = "PASS" if returncode == 0 else "FAIL"
            detail = f"run_fold_seed exited {returncode}"
        except Exception as exc:  # noqa: BLE001 - later fold seeds must still run
            status = "FAIL"
            detail = f"{type(exc).__name__}: {exc}"
        try:
            _copy_fold_identity(ctx, fold_dir)
        except Exception as exc:  # noqa: BLE001 - record copy failure and continue
            status = "FAIL"
            detail += f"; identity copy failed: {type(exc).__name__}: {exc}"
        statuses.append(
            {
                "fold_seed": fold_seed,
                "status": status,
                "seconds": round(time.monotonic() - started, 3),
                "returncode": returncode,
            }
        )
        json_write(ctx["out"] / "folds_status.json", statuses)
    passed = bool(statuses) and all(item["status"] == "PASS" for item in statuses)
    detail = "; ".join(
        f"{item['fold_seed']}={item['status']} (rc={item['returncode']})"
        for item in statuses
    )
    log.write_text(detail + "\n", encoding="utf-8")
    return passed, detail


STAGE_RUNNERS: dict[str, Callable[[dict, Path, int], tuple[bool, str]]] = {
    "env": _stage_env,
    "tests": _stage_tests,
    "data": _stage_data,
    "contract": _stage_contract,
    "smoke": _stage_smoke,
    "folds": _stage_folds,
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


def _valid_fold_seeds(fold_seeds: list[int]) -> bool:
    return (
        bool(fold_seeds)
        and len(fold_seeds) == len(set(fold_seeds))
        and fold_seeds == [
            seed for seed in PREDECLARED_FOLD_SEEDS if seed in fold_seeds
        ]
    )


def main() -> int:
    unknown = [stage for stage in STAGES if stage not in VALID_STAGES]
    if unknown or not STAGES or not _ordered_stages(STAGES) or "folds" not in STAGES:
        raise SystemExit(
            f"configured stages must be an ordered subset of {VALID_STAGES} "
            f"and include folds: {STAGES}"
        )
    if not _valid_fold_seeds(FOLD_SEEDS):
        raise SystemExit(
            f"configured fold seeds must be an ordered, non-empty subset of "
            f"{PREDECLARED_FOLD_SEEDS}: {FOLD_SEEDS}"
        )
    out = KAGGLE_WORKING_DIR / f"b36_{RUN_TAG}"
    rb1 = None
    try:
        b3_path = locate_b3_runner(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        rb3 = load_b3_runner(b3_path)
        b2_path = rb3.locate_b2_runner(
            KAGGLE_INPUT_DIR, extract_dir=KAGGLE_WORKING_DIR / "_unzipped"
        )
        rb2 = rb3.load_b2_runner(b2_path)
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
            "rb3": rb3,
            "fold_seeds": FOLD_SEEDS,
            "identity_verified": True,
        }
        return orchestrate(STAGES, out, context)[1]
    except Exception as exc:  # startup failures still receive compatible status files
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
