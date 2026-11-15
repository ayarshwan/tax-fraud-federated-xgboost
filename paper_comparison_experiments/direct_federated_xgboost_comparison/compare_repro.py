"""Read-only reproducibility comparison for two completed run directories."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taxsyn_fl.manifest import sha256_file


ENVIRONMENT_KEYS = ("python", "platform", "numpy", "pandas", "xgboost", "xgboost_USE_FEDERATED")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _scalar_leaves(value: Any, path: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            out.update(_scalar_leaves(child, child_path))
        return out
    if isinstance(value, list):
        out = {}
        for index, child in enumerate(value):
            out.update(_scalar_leaves(child, f"{path}[{index}]"))
        return out
    return {path: value}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, np.number)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            if value.startswith("[") and value.endswith("]"):
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list) and len(parsed) == 1:
                        return float(parsed[0])
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass
            return None
    return None


def _small_numeric_change(a: Any, b: Any) -> bool:
    x, y = _number(a), _number(b)
    if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
        return False
    difference = abs(x - y)
    return difference < 1e-9 or difference / max(abs(x), abs(y), 1e-300) < 1e-6


def _model_difference(path_a: Path, path_b: Path) -> dict:
    leaves_a, leaves_b = _scalar_leaves(_json(path_a)), _scalar_leaves(_json(path_b))
    all_paths = sorted(set(leaves_a) | set(leaves_b))
    differing = [path for path in all_paths if path not in leaves_a or path not in leaves_b
                 or leaves_a[path] != leaves_b[path]]
    float_only = bool(differing) and all(
        path in leaves_a and path in leaves_b and _small_numeric_change(leaves_a[path], leaves_b[path])
        for path in differing
    )
    return {
        "sha256_equal": sha256_file(path_a) == sha256_file(path_b),
        "float_only": float_only,
        "differing_leaf_count": len(differing),
        "differing_scalar_leaves": [
            {"path": path, "run_a": leaves_a.get(path), "run_b": leaves_b.get(path)}
            for path in differing[:10]
        ],
    }


def _parquet_difference(path_a: Path, path_b: Path) -> dict:
    a, b = pd.read_parquet(path_a), pd.read_parquet(path_b)
    same_columns = list(a.columns) == list(b.columns)
    same_rows = len(a) == len(b)
    numeric: dict[str, float | None] = {}
    if same_rows:
        for column in [name for name in a.columns if name in b.columns]:
            if pd.api.types.is_numeric_dtype(a[column]) and pd.api.types.is_numeric_dtype(b[column]):
                av = a[column].to_numpy()
                bv = b[column].to_numpy()
                try:
                    delta = np.abs(av.astype(float) - bv.astype(float))
                    if len(delta) == 0:
                        numeric[column] = 0.0
                    elif np.isnan(delta).all():
                        numeric[column] = 0.0 if np.array_equal(av, bv, equal_nan=True) else None
                    else:
                        numeric[column] = float(np.nanmax(delta))
                except (TypeError, ValueError):
                    numeric[column] = None
    return {
        "same_columns": same_columns, "columns_a": list(a.columns), "columns_b": list(b.columns),
        "same_row_count": same_rows, "rows_a": len(a), "rows_b": len(b),
        "max_abs_difference_by_numeric_column": numeric,
    }


def _numeric_leaf_difference(a: Any, b: Any) -> tuple[float | None, list[str]]:
    leaves_a, leaves_b = _scalar_leaves(a), _scalar_leaves(b)
    values: list[float] = []
    missing: list[str] = []
    for path in sorted(set(leaves_a) | set(leaves_b)):
        if path not in leaves_a or path not in leaves_b:
            missing.append(path)
            continue
        x, y = _number(leaves_a[path]), _number(leaves_b[path])
        if x is not None and y is not None:
            values.append(abs(x - y))
    return (max(values, default=0.0), missing)


def _clean_contract(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _clean_contract(child)
            for key, child in value.items()
            if "path" not in key.lower() and "created" not in key.lower()
        }
    if isinstance(value, list):
        return [_clean_contract(child) for child in value]
    return value


def _without_informational_time(value: Any) -> Any:
    """Remove wall-clock provenance while retaining substantive configuration/data."""
    if isinstance(value, dict):
        return {
            key: _without_informational_time(child)
            for key, child in value.items()
            # per-run federated-job identity (ids, ports, pids, log paths, durations) is provenance of
            # the session, not of the result: two correct runs always differ in these.
            if key.lower() not in {"seconds", "created", "created_utc", "started_utc",
                                   "job_id", "port", "pid", "log", "seconds_ready", "seconds_total"}
            and "timing" not in key.lower()
        }
    if isinstance(value, list):
        return [_without_informational_time(child) for child in value]
    return value


def _only_informational_time_diff(path_a: Path, path_b: Path) -> bool:
    if path_a.suffix.lower() != ".json":
        return False
    try:
        return _without_informational_time(_json(path_a)) == _without_informational_time(_json(path_b))
    except (OSError, ValueError, TypeError):
        return False


def _timing_comparison(a: dict, b: dict) -> dict:
    out = {}
    for key in sorted(set(a) | set(b)):
        av, bv = a.get(key), b.get(key)
        out[key] = {
            "run_a": av, "run_b": bv,
            "difference_b_minus_a": (float(bv) - float(av))
            if isinstance(av, (int, float)) and isinstance(bv, (int, float)) else None,
        }
    return out


def compare_runs(run_a: str | Path, run_b: str | Path) -> dict:
    """Compare persisted files using their bytes and semantic representations."""
    dir_a, dir_b = Path(run_a), Path(run_b)
    manifest_a, manifest_b = _json(dir_a / "run_manifest.json"), _json(dir_b / "run_manifest.json")
    common = sorted(set(manifest_a.get("artifacts", {})) & set(manifest_b.get("artifacts", {})))
    artifacts = []
    for relative in common:
        path_a, path_b = dir_a / relative, dir_b / relative
        artifacts.append({
            "path": relative,
            "sha256_equal": sha256_file(path_a) == sha256_file(path_b),
            "bytes_equal": path_a.stat().st_size == path_b.stat().st_size,
            "bytes_a": path_a.stat().st_size, "bytes_b": path_b.stat().st_size,
        })

    models: dict[str, dict] = {}
    parquet: dict[str, dict] = {}
    for relative in common:
        if relative.startswith("models/") and relative.endswith(".json"):
            models[relative] = _model_difference(dir_a / relative, dir_b / relative)
        if relative.endswith(".parquet"):
            parquet[relative] = _parquet_difference(dir_a / relative, dir_b / relative)

    metrics_a, metrics_b = _json(dir_a / "metrics.json"), _json(dir_b / "metrics.json")
    metrics_max, metrics_missing = _numeric_leaf_difference(metrics_a, metrics_b)
    metrics = {
        "exact_equal": metrics_a == metrics_b,
        "max_abs_numeric_leaf_difference": metrics_max,
        "missing_leaf_paths": metrics_missing,
    }
    environment_a = {key: manifest_a.get("environment", {}).get(key) for key in ENVIRONMENT_KEYS}
    environment_b = {key: manifest_b.get("environment", {}).get(key) for key in ENVIRONMENT_KEYS}
    model_artifacts = [item for item in artifacts if item["path"].startswith("models/")
                       and item["path"].endswith(".json")]
    manifest = {
        "config_sha256_equal": manifest_a.get("config_sha256") == manifest_b.get("config_sha256"),
        "data_contract_equal": _clean_contract(manifest_a.get("data_contract", {}))
        == _clean_contract(manifest_b.get("data_contract", {})),
        "environment_equal": environment_a == environment_b,
        "environment_a": environment_a, "environment_b": environment_b,
        "model_size_equal": all(item["bytes_equal"] for item in model_artifacts),
        "timings": _timing_comparison(
            manifest_a.get("timings_seconds", {}), manifest_b.get("timings_seconds", {})
        ),
    }
    prediction = parquet.get("test_predictions.parquet", {})
    max_prediction_diff = prediction.get("max_abs_difference_by_numeric_column", {}).get("score")

    ignored_timing_artifacts = [
        item["path"] for item in artifacts
        if not item["sha256_equal"]
        and _only_informational_time_diff(dir_a / item["path"], dir_b / item["path"])
    ]
    all_substantive_hashes_equal = all(
        item["sha256_equal"] or item["path"] in ignored_timing_artifacts for item in artifacts
    )
    predictions_exact = max_prediction_diff == 0
    if all_substantive_hashes_equal and predictions_exact:
        verdict = "EXACT_MATCH"
        explanation = ["All common non-timing artifacts are byte-identical; prediction scores are exact."]
    else:
        differing_model_names = [name for name, value in models.items() if not value["sha256_equal"]]
        model_changes_float_only = bool(differing_model_names) and all(
            models[name]["float_only"] for name in differing_model_names
        )
        non_model_hash_differences = [
            item["path"] for item in artifacts
            if not item["sha256_equal"] and item["path"] not in differing_model_names
            and item["path"] not in ignored_timing_artifacts
        ]
        predictions_close = max_prediction_diff is not None and max_prediction_diff <= 1e-9
        if predictions_close and model_changes_float_only and not non_model_hash_differences:
            verdict = "FLOAT_ONLY_DIFFERENCES"
            explanation = [
                "Prediction scores agree within 1e-9 and every differing model leaf is a tiny numeric change."
            ]
        else:
            verdict = "DIFFERENT"
            explanation = []
            if max_prediction_diff is None:
                explanation.append("Comparable test prediction score columns were not available.")
            elif max_prediction_diff > 1e-9:
                explanation.append(f"Prediction scores differ by as much as {max_prediction_diff:.17g}.")
            if non_model_hash_differences:
                explanation.append("Non-model artifacts differ: " + ", ".join(non_model_hash_differences))
            if differing_model_names and not model_changes_float_only:
                explanation.append("At least one model has a non-tiny or non-numeric leaf difference.")
            if not explanation:
                explanation.append("Artifact bytes differ beyond the allowed float-only model case.")
    if manifest_a.get("timings_seconds") != manifest_b.get("timings_seconds"):
        explanation.append("Manifest timing differences are informational and do not determine the verdict.")
    if ignored_timing_artifacts:
        explanation.append("Timing-only artifact differences ignored: " + ", ".join(ignored_timing_artifacts))

    return {
        "run_a": str(dir_a.resolve()), "run_b": str(dir_b.resolve()),
        "artifacts": artifacts, "models": models, "parquet": parquet,
        "metrics": metrics, "manifest": manifest,
        "ignored_timing_artifacts": ignored_timing_artifacts,
        "max_abs_prediction_diff": max_prediction_diff,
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
