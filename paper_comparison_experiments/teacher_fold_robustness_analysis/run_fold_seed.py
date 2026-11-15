"""Run CF-FSD with one declared audit-fold seed and a fixed training seed."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from b36_config import ORIGINAL_SEED, load_b36_config
from fixed_folds import fixed_fold_seed
from taxsyn_fl.config import load_config
from taxsyn_fl.manifest import environment_record, sha256_file
from taxsyn_fl.pipeline import run_cf_fsd_config


PHASE_DIR = Path(__file__).resolve().parent
FL_ROOT = PHASE_DIR.parent
DEFAULT_B36_CONFIG = PHASE_DIR / "configs" / "b36_fold_seeds.yaml"
FORBIDDEN_COMPONENTS = {"kaggle_out", "phase_b2_outputs", "phase_b3_outputs"}


def _guard_output_dir(path: Path) -> None:
    components = {part.lower() for part in (*path.parts, *path.resolve().parts)}
    prefixed = next(
        (part for part in components if part.startswith(("b1_", "b2_"))), None
    )
    forbidden = prefixed or next(
        (part for part in components if part in FORBIDDEN_COMPONENTS), None
    )
    if forbidden is not None:
        raise ValueError(f"refusing frozen-output-looking path ({forbidden}): {path}")


def _load_default(path: Path, tables: str | Path | None):
    """Let ``tables`` resolve the frozen config's ``${TAXSYN_TABLES}``."""
    if tables is None:
        return load_config(path)
    marker = object()
    previous = os.environ.get("TAXSYN_TABLES", marker)
    os.environ["TAXSYN_TABLES"] = str(tables)
    try:
        return load_config(path)
    finally:
        if previous is marker:
            os.environ.pop("TAXSYN_TABLES", None)
        else:
            os.environ["TAXSYN_TABLES"] = previous


def _load_b1_validator() -> ModuleType:
    path = FL_ROOT / "tools" / "validate_outputs.py"
    spec = importlib.util.spec_from_file_location("b36_b1_validate_outputs", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load B1 validator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _validation_summary(report: dict) -> tuple[list[str], list[str]]:
    passed = [str(item["name"]) for item in report.get("checks", []) if item.get("passed")]
    failed = [str(item["name"]) for item in report.get("checks", []) if not item.get("passed")]
    if not report.get("passed", False) and not failed:
        failed = ["validator"]
    return passed, failed


def _model_hashes(run_dir: Path, folds: int) -> dict[str, str]:
    names = ["student.json"] + [f"teacher_fold{fold}.json" for fold in range(folds)]
    return {
        f"models/{name}": sha256_file(run_dir / "models" / name)
        for name in names
        if (run_dir / "models" / name).is_file()
    }


def _code_ids() -> dict[str, dict[str, str]]:
    sources = {
        "run_fold_seed": Path(__file__),
        "fixed_folds": FL_ROOT / "phase_b35_multiseed_xgb" / "fixed_folds.py",
        "pipeline": FL_ROOT / "src" / "taxsyn_fl" / "pipeline.py",
        "folds": FL_ROOT / "src" / "taxsyn_fl" / "folds.py",
    }
    return {"source_sha256": {name: sha256_file(path) for name, path in sources.items()}}


def _fold_assignment(run_dir: Path, fold_seed: int, training_seed: int) -> dict:
    pseudo = pd.read_parquet(run_dir / "pseudo_targets.parquet")
    audited = pseudo.loc[pseudo["audited"].astype(bool)].copy()
    audited = audited.sort_values(["tax_unit_id", "tax_year"], kind="mergesort")
    folds = audited["audit_fold"].to_numpy(dtype="<i2", copy=True)
    digest = hashlib.sha256(folds.tobytes()).hexdigest()

    fold_counts: dict[str, dict] = {}
    for fold in sorted(int(value) for value in audited["audit_fold"].unique()):
        frame = audited.loc[audited["audit_fold"] == fold]
        clients = {}
        for client, group in frame.groupby("client_id", observed=True, sort=True):
            clients[str(client)] = {
                "rows": int(len(group)),
                "positives": int(group["observed_label"].sum()),
            }
        fold_counts[str(fold)] = {
            "rows": int(len(frame)),
            "positives": int(frame["observed_label"].sum()),
            "clients": clients,
        }
    return {
        "fold_seed": fold_seed,
        "training_seed": training_seed,
        "audit_fold_sha256": digest,
        "fold_counts": fold_counts,
    }


def run_fold_seed(
    fold_seed: int,
    out_dir: str | Path,
    tables: str | Path | None = None,
    training_seed: int = ORIGINAL_SEED,
    cfg=None,
    validate: bool = True,
) -> dict:
    """Run one fold assignment while keeping all XGBoost seeds fixed."""
    if isinstance(fold_seed, bool) or not isinstance(fold_seed, int):
        raise ValueError("fold_seed must be an integer")
    if (
        isinstance(training_seed, bool)
        or not isinstance(training_seed, int)
        or training_seed != ORIGINAL_SEED
    ):
        raise ValueError(f"training_seed must remain {ORIGINAL_SEED}")

    out = Path(out_dir)
    _guard_output_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    record = {
        "fold_seed": fold_seed,
        "training_seed": training_seed,
        "status": "FAIL",
        "seconds": 0.0,
        "validation_passed": False,
        "passed_checks": [],
        "failed_checks": [],
        "model_sha256": {},
        "environment": environment_record(),
        "code_ids": _code_ids(),
    }
    stage = "configuration"
    effective_cfg = None
    try:
        if cfg is None:
            experiment = load_b36_config(DEFAULT_B36_CONFIG)
            cfg = _load_default(experiment.config, tables)
        changes = {"seed": training_seed}
        if tables is not None:
            changes["tables"] = str(tables)
        effective_cfg = replace(cfg, **changes)

        stage = "run"
        with fixed_fold_seed(fold_seed):
            run_cf_fsd_config(effective_cfg, out)

        stage = "fold_assignment"
        assignment = _fold_assignment(out, fold_seed, training_seed)
        _write_json(out / "fold_assignment.json", assignment)

        if validate:
            stage = "validation"
            report = _load_b1_validator().validate_run(out, effective_cfg.tables)
            _write_json(out / "validation_report.json", report)
            record["passed_checks"], record["failed_checks"] = _validation_summary(report)
            record["validation_passed"] = bool(report.get("passed", False))
            record["status"] = "PASS" if record["validation_passed"] else "FAIL"
        else:
            record["status"] = "PASS"
        record["model_sha256"] = _model_hashes(out, effective_cfg.folds)
    except Exception as exc:  # persist an inspectable failure, as in the B3.5 runner
        failure_name = f"{stage}_exception"
        record["failed_checks"].append(failure_name)
        record["error"] = f"{type(exc).__name__}: {exc}"
        if stage == "validation":
            _write_json(
                out / "validation_report.json",
                {
                    "passed": False,
                    "checks": [
                        {"name": failure_name, "passed": False, "detail": record["error"]}
                    ],
                },
            )
        if effective_cfg is not None:
            try:
                record["model_sha256"] = _model_hashes(out, effective_cfg.folds)
            except Exception:
                pass
    finally:
        record["seconds"] = round(time.perf_counter() - began, 6)
        _write_json(out / "fold_record.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-seed", required=True, type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tables", required=True)
    parser.add_argument("--b36-config", default=str(DEFAULT_B36_CONFIG))
    args = parser.parse_args(argv)

    experiment = load_b36_config(args.b36_config)
    if args.fold_seed not in experiment.fold_seeds:
        parser.error(f"fold seed {args.fold_seed} is not declared in {args.b36_config}")
    cfg = _load_default(experiment.config, args.tables)
    result = run_fold_seed(
        args.fold_seed,
        args.out,
        tables=args.tables,
        training_seed=experiment.training_seed,
        cfg=cfg,
    )
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
