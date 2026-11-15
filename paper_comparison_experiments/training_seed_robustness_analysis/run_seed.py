"""Run one declared B3.5 seed across Direct, CF-FSD, and B3 references."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import direct_b2
import local_central_b3
import validate_b3
import validate_direct
from b35_config import ALLOWED_METHODS, load_b35_config
from b3_config import load_b3_config
from direct_config import load_direct_config
from fixed_folds import fixed_fold_seed
from taxsyn_fl.config import load_config
from taxsyn_fl.manifest import environment_record, sha256_file
from taxsyn_fl.pipeline import run_cf_fsd_config


PHASE_DIR = Path(__file__).resolve().parent
FL_ROOT = PHASE_DIR.parent
DEFAULT_B35_CONFIG = PHASE_DIR / "configs" / "b35_seeds.yaml"
FORBIDDEN_COMPONENTS = {"kaggle_out", "phase_b2_outputs", "phase_b3_outputs"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _load_b1_validator() -> ModuleType:
    path = FL_ROOT / "tools" / "validate_outputs.py"
    spec = importlib.util.spec_from_file_location("b35_b1_validate_outputs", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load B1 validator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_report(run_dir: Path, report: dict) -> None:
    (run_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )


def _validation_summary(report: dict) -> tuple[list[str], list[str]]:
    passed = [str(item["name"]) for item in report.get("checks", []) if item.get("passed")]
    failed = [str(item["name"]) for item in report.get("checks", []) if not item.get("passed")]
    if not report.get("passed", False) and not failed:
        failed = ["validator"]
    return passed, failed


def _model_hashes(run_dir: Path, method: str, folds: int | None = None) -> dict[str, str]:
    if method == "direct":
        names = ["direct.json"]
    elif method == "cf_fsd":
        names = ["student.json"] + [f"teacher_fold{fold}.json" for fold in range(folds or 0)]
    else:
        names = [f"local_{state}.json" for state in ("CA", "FL", "IL", "NY", "TX")]
        names.append("centralized.json")
    return {
        f"models/{name}": sha256_file(run_dir / "models" / name)
        for name in names
        if (run_dir / "models" / name).is_file()
    }


def _code_ids() -> dict[str, Any]:
    sources = {
        "run_seed": Path(__file__),
        "fixed_folds": PHASE_DIR / "fixed_folds.py",
        "b1_pipeline": FL_ROOT / "src" / "taxsyn_fl" / "pipeline.py",
        "b2_runner": FL_ROOT / "phase_b2_direct_fedxgb" / "direct_b2.py",
        "b3_runner": FL_ROOT / "phase_b3_local_centralized_xgb" / "local_central_b3.py",
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=FL_ROOT, capture_output=True,
            text=True, check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - provenance best effort
        commit = None
    return {
        "git_commit": commit,
        "source_sha256": {name: sha256_file(path) for name, path in sources.items()},
    }


def _overrides_for(cfg_overrides: dict | None, method: str) -> dict:
    if not cfg_overrides:
        return {}
    value = cfg_overrides.get(method, {})
    if not isinstance(value, dict):
        raise ValueError(f"cfg_overrides[{method!r}] must be a mapping")
    return value


def _load_default(loader, path: Path, tables: str | Path | None):
    """Let a CLI ``--tables`` value resolve the standard ${TAXSYN_TABLES} config."""
    if tables is None:
        return loader(path)
    marker = object()
    previous = os.environ.get("TAXSYN_TABLES", marker)
    os.environ["TAXSYN_TABLES"] = str(tables)
    try:
        return loader(path)
    finally:
        if previous is marker:
            os.environ.pop("TAXSYN_TABLES", None)
        else:
            os.environ["TAXSYN_TABLES"] = previous


def run_seed(
    seed: int,
    out_dir: str | Path,
    tables: str | Path | None = None,
    methods: list[str] | tuple[str, ...] | None = None,
    fold_seed: int = 20260819,
    cfg_overrides: dict | None = None,
    b1_cfg=None,
    b2_cfg=None,
    b3_cfg=None,
    validate: bool = True,
) -> dict:
    """Run all requested methods for one seed and persist an audit-friendly record."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if fold_seed != 20260819:
        raise ValueError("fold_seed must remain 20260819")
    selected = list(methods or ("direct", "cf_fsd", "local_central"))
    if not selected or len(set(selected)) != len(selected) or set(selected) - ALLOWED_METHODS:
        raise ValueError(f"methods must be unique members of {sorted(ALLOWED_METHODS)}")

    out = Path(out_dir)
    _guard_output_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    started_utc = _utc_now()
    records: dict[str, dict] = {}

    configs = load_b35_config(DEFAULT_B35_CONFIG).configs
    supplied = {"direct": b2_cfg, "cf_fsd": b1_cfg, "local_central": b3_cfg}
    loaders = {"direct": load_direct_config, "cf_fsd": load_config, "local_central": load_b3_config}
    loaded = {
        method: supplied[method]
        if supplied[method] is not None
        else _load_default(loaders[method], configs[method], tables)
        for method in selected
    }

    for method in selected:
        run_dir = out / ("b3" if method == "local_central" else method)
        began = time.perf_counter()
        cfg = loaded[method]
        changes = _overrides_for(cfg_overrides, method)
        if tables is not None:
            changes = {**changes, "tables": str(tables)}
        changes["seed"] = seed
        cfg = replace(cfg, **changes)
        record = {
            "status": "FAIL",
            "seconds": 0.0,
            "run_dir": str(run_dir.resolve()),
            "validation_passed": False,
            "passed_checks": [],
            "failed_checks": [],
            "model_sha256": {},
            "federated_jobs": 1 if method == "direct" else (cfg.folds + 1 if method == "cf_fsd" else 0),
        }
        stage = "run"
        try:
            if method == "direct":
                direct_b2.run_direct_b2(cfg, run_dir)
            elif method == "cf_fsd":
                with fixed_fold_seed(fold_seed):
                    run_cf_fsd_config(cfg, run_dir)
            else:
                local_central_b3.run_b3(cfg, run_dir)

            if validate:
                stage = "validation"
                if method == "direct":
                    report = validate_direct.validate_run(run_dir, cfg.tables)
                elif method == "cf_fsd":
                    report = _load_b1_validator().validate_run(run_dir, cfg.tables)
                else:
                    report = validate_b3.validate_run(run_dir, cfg.tables, retrain=False)
                _write_report(run_dir, report)
                record["passed_checks"], record["failed_checks"] = _validation_summary(report)
                record["validation_passed"] = bool(report.get("passed", False))
                record["status"] = "PASS" if report.get("passed", False) else "FAIL"
            else:
                record["status"] = "PASS"
            record["model_sha256"] = _model_hashes(
                run_dir, method, getattr(cfg, "folds", None)
            )
        except Exception as exc:  # keep the other declared methods running
            failure_name = f"{stage}_exception"
            record["failed_checks"].append(failure_name)
            record["error"] = f"{type(exc).__name__}: {exc}"
            if stage == "validation":
                _write_report(
                    run_dir,
                    {
                        "passed": False,
                        "checks": [
                            {"name": failure_name, "passed": False, "detail": record["error"]}
                        ],
                    },
                )
            if run_dir.exists():
                try:
                    record["model_sha256"] = _model_hashes(
                        run_dir, method, getattr(cfg, "folds", None)
                    )
                except Exception:
                    pass
        finally:
            record["seconds"] = round(time.perf_counter() - began, 6)
            records[method] = record

    result = {
        "seed": seed,
        "fold_seed": fold_seed,
        "started_utc": started_utc,
        "finished_utc": _utc_now(),
        "status": "PASS" if all(item["status"] == "PASS" for item in records.values()) else "FAIL",
        "methods": records,
        "environment": environment_record(),
        "code_ids": _code_ids(),
    }
    (out / "seed_record.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tables", required=True)
    parser.add_argument("--methods", nargs="+", choices=sorted(ALLOWED_METHODS))
    parser.add_argument("--b35-config", default=str(DEFAULT_B35_CONFIG))
    args = parser.parse_args(argv)
    experiment = load_b35_config(args.b35_config)
    if args.seed not in experiment.seeds:
        parser.error(f"seed {args.seed} is not declared in {args.b35_config}")
    selected = args.methods or experiment.methods
    result = run_seed(
        args.seed, args.out, tables=args.tables, methods=selected,
        fold_seed=experiment.fold_seed,
        b1_cfg=_load_default(load_config, experiment.configs["cf_fsd"], args.tables)
        if "cf_fsd" in selected else None,
        b2_cfg=_load_default(load_direct_config, experiment.configs["direct"], args.tables)
        if "direct" in selected else None,
        b3_cfg=_load_default(load_b3_config, experiment.configs["local_central"], args.tables)
        if "local_central" in selected else None,
    )
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
