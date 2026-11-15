"""Read-only reproducibility comparison for two Phase B3 run directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taxsyn_fl.manifest import sha256_file


ENVIRONMENT_KEYS = ("python", "platform", "numpy", "pandas", "xgboost",
                    "xgboost_USE_FEDERATED", "xgboost_USE_OPENMP")
VOLATILE_EXACT = {"seconds", "train_seconds", "created", "created_utc", "started_utc",
                  "job_id", "port", "pid", "log", "seconds_ready", "seconds_total"}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _volatile(key: str) -> bool:
    lower = key.lower()
    return (lower in VOLATILE_EXACT or lower.startswith("timings") or
            lower.endswith("_seconds") or "runtime" in lower)


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _clean(child) for key, child in value.items() if not _volatile(str(key))}
    if isinstance(value, list):
        return [_clean(child) for child in value]
    return value


def _clean_contract(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _clean_contract(child) for key, child in value.items()
                if "path" not in key.lower() and not _volatile(key)}
    if isinstance(value, list):
        return [_clean_contract(child) for child in value]
    return value


def _semantic_json_equal(a: Path, b: Path) -> bool:
    try:
        return _clean(_json(a)) == _clean(_json(b))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _semantic_sha(path: Path) -> str:
    payload = json.dumps(_clean(_json(path)), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _scalar_leaves(value: Any, path: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            out.update(_scalar_leaves(child, f"{path}.{key}" if path else str(key)))
        return out
    if isinstance(value, list):
        out = {}
        for index, child in enumerate(value):
            out.update(_scalar_leaves(child, f"{path}[{index}]"))
        return out
    return {path: value}


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list) and len(parsed) == 1:
                    return float(parsed[0])
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
    return None


def _relative_difference(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _model_difference(path_a: Path, path_b: Path) -> dict:
    a, b = _scalar_leaves(_json(path_a)), _scalar_leaves(_json(path_b))
    differing = [path for path in sorted(set(a) | set(b))
                 if path not in a or path not in b or a[path] != b[path]]
    float_only = True
    details = []
    max_relative = 0.0
    for path in differing:
        av, bv = _number(a.get(path)), _number(b.get(path))
        relative = None
        small = False
        if path in a and path in b and av is not None and bv is not None and math.isfinite(av) and math.isfinite(bv):
            relative = _relative_difference(av, bv)
            max_relative = max(max_relative, relative)
            small = relative < 1e-6
        if not small:
            float_only = False
        if len(details) < 10:
            details.append({"path": path, "run_a": a.get(path), "run_b": b.get(path),
                            "relative_difference": relative})
    return {"sha256_equal": sha256_file(path_a) == sha256_file(path_b),
            "differing_leaf_count": len(differing),
            "differing_scalar_leaves": details,
            "float_leaves_only_within_relative_1e_6": bool(float_only),
            "max_relative_float_leaf_difference": max_relative}


def _numeric_leaf_difference(a: Any, b: Any) -> tuple[float, list[str], list[str]]:
    left, right = _scalar_leaves(a), _scalar_leaves(b)
    maximum, missing, unequal_non_numeric = 0.0, [], []
    for path in sorted(set(left) | set(right)):
        if path not in left or path not in right:
            missing.append(path)
            continue
        av, bv = _number(left[path]), _number(right[path])
        if av is not None and bv is not None:
            maximum = max(maximum, abs(av - bv))
        elif left[path] != right[path]:
            unequal_non_numeric.append(path)
    return maximum, missing, unequal_non_numeric


def _score_differences(dir_a: Path, dir_b: Path) -> tuple[dict[str, float | None], bool]:
    files = (("local_scores_test.parquet", [f"score_{state}" for state in ("CA", "FL", "IL", "NY", "TX")]),
             ("centralized_test_predictions.parquet", ["score"]))
    differences: dict[str, float | None] = {}
    structurally_equal = True
    for filename, columns in files:
        a, b = pd.read_parquet(dir_a / filename), pd.read_parquet(dir_b / filename)
        keys = [column for column in ("tax_unit_id", "tax_year") if column in a and column in b]
        if len(a) != len(b) or list(a.columns) != list(b.columns) or not a[keys].equals(b[keys]):
            structurally_equal = False
        for column in columns:
            label = f"{filename}:{column}"
            if column not in a or column not in b or len(a) != len(b):
                differences[label] = None
                structurally_equal = False
                continue
            av, bv = a[column].to_numpy(), b[column].to_numpy()
            delta = np.abs(av.astype(float) - bv.astype(float))
            differences[label] = float(np.nanmax(delta)) if len(delta) else 0.0
    return differences, structurally_equal


def compare_runs(run_a: str | Path, run_b: str | Path) -> dict:
    """Compare two B3 runs, ignoring only session/timing provenance."""
    a, b = Path(run_a), Path(run_b)
    ma, mb = _json(a / "run_manifest.json"), _json(b / "run_manifest.json")
    names = sorted(set(ma.get("artifacts", {})) | set(mb.get("artifacts", {})))
    artifacts = []
    for name in names:
        pa, pb = a / name, b / name
        present_a, present_b = pa.is_file(), pb.is_file()
        raw_equal = present_a and present_b and sha256_file(pa) == sha256_file(pb)
        normalized_equal = raw_equal
        semantic_a = semantic_b = None
        if present_a and present_b and pa.suffix.lower() == ".json":
            normalized_equal = _semantic_json_equal(pa, pb)
            semantic_a, semantic_b = _semantic_sha(pa), _semantic_sha(pb)
        artifacts.append({"path": name, "present_a": present_a, "present_b": present_b,
                          "sha256_equal": bool(raw_equal),
                          "sha256_equal_ignoring_volatile": bool(normalized_equal),
                          "normalized_sha256_a": semantic_a, "normalized_sha256_b": semantic_b})

    model_names = sorted(name for name in names if name.startswith("models/") and name.endswith(".json"))
    models = {name: _model_difference(a / name, b / name) for name in model_names
              if (a / name).is_file() and (b / name).is_file()}
    scores, scores_structural = _score_differences(a, b)
    metrics_a, metrics_b = _json(a / "metrics.json"), _json(b / "metrics.json")
    metrics_max, metrics_missing, metrics_non_numeric = _numeric_leaf_difference(metrics_a, metrics_b)
    env_a = {key: ma.get("environment", {}).get(key) for key in ENVIRONMENT_KEYS}
    env_b = {key: mb.get("environment", {}).get(key) for key in ENVIRONMENT_KEYS}
    manifest = {
        "config_sha256_equal": ma.get("config_sha256") == mb.get("config_sha256"),
        "data_contract_equal": _clean_contract(ma.get("data_contract", {})) ==
                               _clean_contract(mb.get("data_contract", {})),
        "environment_equal": env_a == env_b, "environment_a": env_a, "environment_b": env_b,
    }
    exact_artifacts = bool(artifacts) and all(item["sha256_equal_ignoring_volatile"] for item in artifacts)
    scores_exact = scores_structural and all(value == 0 for value in scores.values())
    explanation = []
    if exact_artifacts and scores_exact:
        verdict = "EXACT_MATCH"
        explanation.append("All manifest artifacts match after volatile provenance is removed; all scores are exact.")
    else:
        scores_close = scores_structural and all(value is not None and value <= 1e-6
                                                 for value in scores.values())
        metrics_close = metrics_max <= 1e-6 and not metrics_missing and not metrics_non_numeric
        complete_models = len(models) == len(model_names) and set(ma.get("artifacts", {})) == set(mb.get("artifacts", {}))
        models_close = complete_models and all(
            item["sha256_equal"] or item["float_leaves_only_within_relative_1e_6"]
            for item in models.values())
        if scores_close and metrics_close and models_close:
            verdict = "NUMERICALLY_EQUIVALENT"
            explanation.append("Scores and metric leaves agree within 1e-6; model differences are only tiny float leaves.")
        else:
            verdict = "NON-REPRODUCIBLE"
            if not scores_close:
                explanation.append("At least one score column is missing, misaligned, or differs by more than 1e-6.")
            if not metrics_close:
                explanation.append("Metrics contain missing/unequal leaves or a numeric difference above 1e-6.")
            if not models_close:
                explanation.append("Model artifacts are missing or contain a non-float/relative >=1e-6 difference.")
    ignored = [item["path"] for item in artifacts
               if not item["sha256_equal"] and item["sha256_equal_ignoring_volatile"]]
    if ignored:
        explanation.append("Volatile-only JSON differences ignored: " + ", ".join(ignored))
    return {
        "run_a": str(a.resolve()), "run_b": str(b.resolve()), "artifacts": artifacts,
        "models": models, "max_abs_difference_by_score_column": scores,
        "max_abs_diff_per_score_column": scores,
        "metrics": {"max_abs_numeric_leaf_difference": metrics_max,
                    "missing_leaf_paths": metrics_missing,
                    "unequal_non_numeric_leaf_paths": metrics_non_numeric},
        "metrics_max_abs_diff": metrics_max,
        "manifest": manifest, "ignored_volatile_artifacts": ignored,
        "verdict": verdict, "explanation": explanation,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", required=True, type=Path)
    parser.add_argument("--run-b", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if _inside(args.out, args.run_a) or _inside(args.out, args.run_b):
        parser.error("OUT must not be inside either input run directory")
    result = compare_runs(args.run_a, args.run_b)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
