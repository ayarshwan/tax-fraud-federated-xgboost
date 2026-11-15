"""Static inspection and empirical probes for Phase B3.5 seed sensitivity."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import local_central_b3
from b3_config import B3Config, load_b3_config
from taxsyn_fl.folds import balanced_audit_folds
from taxsyn_fl.manifest import sha256_file
from taxsyn_fl.pipeline import DEFAULT_PARAMS, STUDENT_PARAMS


PHASE_DIR = Path(__file__).resolve().parent
FL_ROOT = PHASE_DIR.parent
DEFAULT_B3_CONFIG = (
    FL_ROOT / "phase_b3_local_centralized_xgb" / "configs"
    / "b3_local_central_state5_standard.yaml"
)
MODEL_NAMES = [f"local_{state}" for state in ("CA", "FL", "IL", "NY", "TX")] + [
    "centralized"
]


def inspect_static(params_by_method: dict[str, dict]) -> dict[str, dict]:
    """Describe whether each effective XGBoost parameter set uses seeded sampling."""
    allowed = {"direct", "cf_fsd_teacher", "cf_fsd_student", "local", "centralized"}
    unknown = set(params_by_method) - allowed
    if unknown:
        raise ValueError(f"unknown methods for static inspection: {sorted(unknown)}")
    result: dict[str, dict] = {}
    for method, params in params_by_method.items():
        if not isinstance(params, dict):
            raise ValueError(f"parameters for {method} must be a mapping")
        subsample = float(params.get("subsample", 1.0))
        bytree = float(params.get("colsample_bytree", 1.0))
        bylevel = float(params.get("colsample_bylevel", 1.0))
        bynode = float(params.get("colsample_bynode", 1.0))
        sampling_method = str(params.get("sampling_method", "uniform"))
        mechanisms = []
        if subsample < 1.0:
            mechanisms.append("subsample")
        if bytree < 1.0:
            mechanisms.append("colsample_bytree")
        if bylevel < 1.0:
            mechanisms.append("colsample_bylevel")
        if bynode < 1.0:
            mechanisms.append("colsample_bynode")
        if sampling_method == "gradient_based" and subsample < 1.0:
            mechanisms.append("gradient_based row sampling")
        non_xgb = []
        if method.startswith("cf_fsd"):
            non_xgb.append(
                "audit fold assignment (numpy default_rng in taxsyn_fl.folds."
                "balanced_audit_folds, coupled to cfg.seed in B1; held fixed in B3.5)"
            )
        if method.startswith("cf_fsd"):
            evidence = ["fl/src/taxsyn_fl/pipeline.py", "fl/src/taxsyn_fl/folds.py"]
        elif method == "direct":
            evidence = [
                "fl/src/taxsyn_fl/pipeline.py",
                "fl/phase_b2_direct_fedxgb/direct_b2.py",
            ]
        else:
            evidence = [
                "fl/src/taxsyn_fl/pipeline.py",
                "fl/phase_b3_local_centralized_xgb/local_central_b3.py",
            ]
        result[method] = {
            "subsample": subsample,
            "colsample_bytree": bytree,
            "colsample_bylevel": bylevel,
            "colsample_bynode": bynode,
            "sampling_method": sampling_method,
            "tree_method": params.get("tree_method"),
            "seed_changes_training": bool(mechanisms),
            "stochastic_mechanisms": mechanisms,
            "non_xgboost_seeded_components": non_xgb,
            "evidence": evidence,
        }
    return result


def _trees(path: Path) -> list[Any] | None:
    value = json.loads(path.read_text(encoding="utf-8"))

    def find(item):
        if isinstance(item, dict):
            if isinstance(item.get("trees"), list):
                return item["trees"]
            for child in item.values():
                found = find(child)
                if found is not None:
                    return found
        return None

    return find(value)


def _differing_trees(left: Path, right: Path) -> int | None:
    a, b = _trees(left), _trees(right)
    if a is None or b is None:
        return None
    count = abs(len(a) - len(b))
    count += sum(
        json.dumps(x, sort_keys=True, separators=(",", ":"))
        != json.dumps(y, sort_keys=True, separators=(",", ":"))
        for x, y in zip(a, b)
    )
    return int(count)


def _prediction_columns(run: Path) -> dict[str, np.ndarray]:
    local = pd.read_parquet(run / "local_scores_test.parquet")
    central = pd.read_parquet(run / "centralized_test_predictions.parquet")
    result = {
        f"local_{state}": local[f"score_{state}"].to_numpy(float)
        for state in ("CA", "FL", "IL", "NY", "TX")
    }
    result["centralized"] = central["score"].to_numpy(float)
    return result


def _compare_runs(left: Path, right: Path) -> dict:
    left_predictions = _prediction_columns(left)
    right_predictions = _prediction_columns(right)
    models = {}
    for name in MODEL_NAMES:
        first = left / "models" / f"{name}.json"
        second = right / "models" / f"{name}.json"
        first_hash, second_hash = sha256_file(first), sha256_file(second)
        differing_trees = _differing_trees(first, second)
        models[name] = {
            "seed_a_sha256": first_hash,
            "seed_b_sha256": second_hash,
            "hashes_differ": first_hash != second_hash,
            "max_abs_prediction_difference": float(
                np.max(np.abs(left_predictions[name] - right_predictions[name]))
            ),
            "differing_trees": differing_trees,
            "number_of_differing_trees": differing_trees,
        }
    return {
        "models": models,
        "any_model_hash_differs": any(item["hashes_differ"] for item in models.values()),
        "maximum_prediction_difference": max(
            item["max_abs_prediction_difference"] for item in models.values()
        ),
    }


def _positive_spread(frame: pd.DataFrame, folds: np.ndarray, n_folds: int) -> tuple[bool, dict]:
    details = {}
    passed = True
    for client, indices in frame.groupby("client_id", observed=True).groups.items():
        idx = np.asarray(list(indices), dtype=int)
        positive = idx[frame.loc[idx, "observed_positive_gap"].to_numpy(int) == 1]
        counts = np.bincount(folds[positive], minlength=n_folds).tolist()
        balanced = max(counts, default=0) - min(counts, default=0) <= 1
        details[str(client)] = {"positive_fold_counts": counts, "spread_evenly": balanced}
        passed = passed and balanced
    return passed, details


def _fold_probe(training_rows: Path, seed_a: int, seed_b: int, n_folds: int = 5) -> dict:
    rows = pd.read_parquet(
        training_rows, columns=["tax_unit_id", "tax_year", "client_id", "observed_label"]
    ).reset_index(drop=True)
    audits = rows.rename(columns={"observed_label": "observed_positive_gap"})
    first = balanced_audit_folds(
        audits, "client_id", "observed_positive_gap", n_folds=n_folds, seed=seed_a
    )
    second = balanced_audit_folds(
        audits, "client_id", "observed_positive_gap", n_folds=n_folds, seed=seed_b
    )
    first_ok, first_details = _positive_spread(audits, first, n_folds)
    second_ok, second_details = _positive_spread(audits, second, n_folds)
    return {
        "seed_a": seed_a,
        "seed_b": seed_b,
        "audited_rows": len(audits),
        "fraction_rows_with_different_fold": float(np.mean(first != second)),
        "positives_spread_across_folds": {
            str(seed_a): {"passed": first_ok, "clients": first_details},
            str(seed_b): {"passed": second_ok, "clients": second_details},
        },
        "each_client_positives_spread_seed_a": first_ok,
        "each_client_positives_spread_seed_b": second_ok,
    }


def _effective_static(cfg: B3Config) -> dict:
    binary = {**DEFAULT_PARAMS, **cfg.xgb_params, "seed": cfg.seed, "scale_pos_weight": cfg.pos_scale}
    student = {**STUDENT_PARAMS, **cfg.xgb_params, "seed": cfg.seed}
    return inspect_static(
        {
            "direct": binary,
            "cf_fsd_teacher": binary,
            "cf_fsd_student": student,
            "local": binary,
            "centralized": binary,
        }
    )


def probe(
    tables: str | Path,
    out_dir: str | Path,
    seeds: tuple[int, int] = (20260819, 20260820),
    config: str | Path | B3Config = DEFAULT_B3_CONFIG,
) -> dict:
    """Run stochastic and full-sampling B3 pairs, then compare their artifacts."""
    if len(seeds) != 2 or seeds[0] == seeds[1]:
        raise ValueError("probe requires two distinct seeds")
    if isinstance(config, B3Config):
        cfg = config
    else:
        marker = object()
        previous = os.environ.get("TAXSYN_TABLES", marker)
        os.environ["TAXSYN_TABLES"] = str(tables)
        try:
            cfg = load_b3_config(config)
        finally:
            if previous is marker:
                os.environ.pop("TAXSYN_TABLES", None)
            else:
                os.environ["TAXSYN_TABLES"] = previous
    cfg = replace(cfg, tables=str(tables))
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[Path]] = {"actual": [], "control": []}
    for condition in ("actual", "control"):
        for seed in seeds:
            params = dict(cfg.xgb_params)
            if condition == "control":
                params.update({"subsample": 1.0, "colsample_bytree": 1.0})
            current = replace(cfg, seed=seed, xgb_params=params)
            destination = root / condition / f"seed_{seed}"
            local_central_b3.run_b3(current, destination)
            runs[condition].append(destination)

    empirical = {
        condition: _compare_runs(paths[0], paths[1]) for condition, paths in runs.items()
    }
    folds = _fold_probe(runs["actual"][0] / "training_rows.parquet", *seeds)
    actual_changes = bool(
        empirical["actual"]["any_model_hash_differs"]
        or empirical["actual"]["maximum_prediction_difference"] > 0
    )
    control_changes = bool(
        empirical["control"]["any_model_hash_differs"]
        or empirical["control"]["maximum_prediction_difference"] > 0
    )
    fold_changes = folds["fraction_rows_with_different_fold"] > 0
    report = {
        "static": _effective_static(cfg),
        "empirical": empirical,
        "folds": folds,
        "conclusion": {
            "seed_changes_training_actual": actual_changes,
            "seed_changes_training_control": control_changes,
            "fold_assignment_depends_on_seed": fold_changes,
            "explanation": (
                "The booleans are computed from model hashes/predictions and fold assignments. "
                f"Actual sampling changed training={actual_changes}; full-sampling control changed "
                f"training={control_changes}; audit folds changed={fold_changes}."
            ),
        },
    }
    (root / "seed_sensitivity_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    probe_parser = subparsers.add_parser("probe")
    probe_parser.add_argument("--tables", required=True)
    probe_parser.add_argument("--out", required=True)
    probe_parser.add_argument("--config", default=str(DEFAULT_B3_CONFIG))
    probe_parser.add_argument("--seeds", nargs=2, type=int, default=(20260819, 20260820))
    args = parser.parse_args(argv)
    if args.command == "probe":
        probe(args.tables, args.out, tuple(args.seeds), args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
