"""Read-only, paired comparison of a Direct B2 run with a frozen CF-FSD B1 run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taxsyn_fl.bootstrap import clustered_ap_difference
from taxsyn_fl.manifest import sha256_file
from taxsyn_fl.metrics import binary_metrics, capture_at_budget, client_report, topk_precision_recall


STATES = ("CA", "FL", "IL", "NY", "TX")
CSV_COLUMNS = (
    "group", "metric", "direct", "cf_fsd", "abs_diff", "rel_diff_pct",
    "higher_is_better", "cf_fsd_better",
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _precondition(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({"name": name, "passed": bool(passed), "detail": detail})


def _metric_row(group: str, metric: str, direct: Any, cf: Any,
                higher_is_better: bool | None) -> dict:
    numeric = isinstance(direct, (int, float, np.number)) and isinstance(
        cf, (int, float, np.number)
    ) and not isinstance(direct, (bool, np.bool_)) and not isinstance(cf, (bool, np.bool_))
    if numeric:
        direct, cf = float(direct), float(cf)
        difference = cf - direct
        relative = None if direct == 0 else 100.0 * difference / direct
        if abs(difference) < 1e-12 or higher_is_better is None:
            better = None
        else:
            better = difference > 0 if higher_is_better else difference < 0
    else:
        difference = relative = better = None
    return {
        "group": group, "metric": metric, "direct": direct, "cf_fsd": cf,
        "abs_diff": difference, "rel_diff_pct": relative,
        "higher_is_better": higher_is_better, "cf_fsd_better": better,
    }


def _recompute(frame: pd.DataFrame) -> dict:
    y = frame["latent_positive_gap"].to_numpy()
    # Keep the stored float32 dtype: the runners scored float32 predictions, and a float64 cast
    # changes Brier arithmetic by ~1e-9, which would trip the strict cross-check below.
    score = frame["score"].to_numpy()
    weight = frame["panel_weight"].to_numpy(float)
    gap = frame["true_tax_gap_amount"].to_numpy(float)
    return {
        "test_latent": binary_metrics(y, score, weight),
        "test_topk": {
            "1pct": topk_precision_recall(y, score, weight, 0.01),
            "5pct": topk_precision_recall(y, score, weight, 0.05),
        },
        "capture": {
            "1pct": capture_at_budget(gap, score, weight, 0.01),
            "5pct": capture_at_budget(gap, score, weight, 0.05),
        },
        "test_clients": client_report(
            y, score, frame["client_id"].to_numpy(), weight, gap
        ),
    }


def _numeric_discrepancies(expected: Any, actual: Any, prefix: str = "") -> list[tuple[str, float]]:
    """Compare the recomputed metric tree against the corresponding persisted leaves."""
    out: list[tuple[str, float]] = []
    if isinstance(expected, dict):
        for key, value in expected.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if not isinstance(actual, dict) or key not in actual:
                out.append((path, float("inf")))
            else:
                out.extend(_numeric_discrepancies(value, actual[key], path))
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            out.append((prefix, abs(float(expected) - float(actual))))
        except (TypeError, ValueError):
            out.append((prefix, float("inf")))
    return out


def _contract(run: Path, manifest: dict) -> dict:
    path = run / "data_contract.json"
    return _json(path) if path.exists() else dict(manifest.get("data_contract", {}))


def _tree_count(path: Path) -> int:
    root = _json(path)

    def find(value: Any) -> list | None:
        if isinstance(value, dict):
            if isinstance(value.get("trees"), list):
                return value["trees"]
            for child in value.values():
                found = find(child)
                if found is not None:
                    return found
        return None

    trees = find(root)
    if trees is None:
        raise ValueError(f"cannot find trees in model: {path}")
    return len(trees)


def _job_counts(cf_run: Path, direct_run: Path, cf_manifest: dict,
                direct_manifest: dict) -> tuple[int, int, dict]:
    sources: dict[str, str] = {}
    teachers_path = cf_run / "teachers.json"
    if teachers_path.exists() and cf_manifest.get("student_job") is not None:
        cf_jobs = len(_json(teachers_path)) + 1
        sources["cf_fsd"] = "derived from teachers.json plus run_manifest student_job"
    else:
        cf_jobs = 6
        sources["cf_fsd"] = "fallback constant (job records absent)"
    training_path = direct_run / "direct_training.json"
    direct_training = _json(training_path) if training_path.exists() else {}
    if direct_training.get("job") is not None or direct_manifest.get("job") is not None:
        direct_jobs = 1
        sources["direct"] = "derived from direct_training.json/run_manifest job"
    else:
        direct_jobs = 1
        sources["direct"] = "fallback constant (job record absent)"
    return cf_jobs, direct_jobs, sources


def _aligned_direct(cf: pd.DataFrame, direct: pd.DataFrame) -> pd.DataFrame | None:
    keys = ["tax_unit_id", "tax_year"]
    if direct.duplicated(keys).any() or cf.duplicated(keys).any():
        return None
    indexed = direct.set_index(keys, drop=False)
    wanted = pd.MultiIndex.from_frame(cf[keys])
    if not wanted.isin(indexed.index).all():
        return None
    return indexed.loc[wanted].reset_index(drop=True)


def compare(cf_run: str | Path, direct_run: str | Path, reps: int = 500,
            seed: int = 20260819) -> dict:
    """Compute comparison data without writing to either input run."""
    if reps <= 0:
        raise ValueError("reps must be positive")
    cf_dir, direct_dir = Path(cf_run), Path(direct_run)
    cf_manifest = _json(cf_dir / "run_manifest.json")
    direct_manifest = _json(direct_dir / "run_manifest.json")
    cf_contract = _contract(cf_dir, cf_manifest)
    direct_contract = _contract(direct_dir, direct_manifest)
    cf_pred = pd.read_parquet(cf_dir / "test_predictions.parquet")
    direct_pred = pd.read_parquet(direct_dir / "test_predictions.parquet")

    checks: list[dict] = []
    for name in ("release_id",):
        a, b = cf_contract.get(name), direct_contract.get(name)
        _precondition(checks, name, a == b, f"B1={a!r}; B2={b!r}")
    for split in ("train", "validation", "test"):
        a = cf_contract.get("rows", {}).get(split)
        b = direct_contract.get("rows", {}).get(split)
        _precondition(checks, f"rows.{split}", a == b, f"B1={a!r}; B2={b!r}")
    a, b = cf_contract.get("feature_count"), direct_contract.get("feature_count")
    _precondition(checks, "feature_count", a == b, f"B1={a!r}; B2={b!r}")
    for name in ("feature_names_sha256", "train_keys_sha256", "test_keys_sha256"):
        if name not in cf_contract:
            _precondition(checks, name, True, "not recorded in B1")
        elif name not in direct_contract:
            _precondition(checks, name, False, "recorded in B1 but not in B2")
        else:
            a, b = cf_contract[name], direct_contract[name]
            _precondition(checks, name, a == b, f"B1={a!r}; B2={b!r}")
    cf_keys = cf_pred[["tax_unit_id", "tax_year"]].reset_index(drop=True)
    direct_keys = direct_pred[["tax_unit_id", "tax_year"]].reset_index(drop=True)
    _precondition(
        checks, "test_key_order", cf_keys.equals(direct_keys),
        f"identical ordered keys={cf_keys.equals(direct_keys)}; rows B1={len(cf_keys)}, B2={len(direct_keys)}",
    )
    a, b = cf_contract.get("clients"), direct_contract.get("clients")
    _precondition(checks, "clients", a == b, f"B1={a!r}; B2={b!r}")
    for name in ("operational_audits_train", "operational_audit_positives_train"):
        a, b = cf_contract.get(name), direct_contract.get(name)
        _precondition(checks, name, a == b, f"B1={a!r}; B2={b!r}")
    cf_env, direct_env = cf_manifest.get("environment", {}), direct_manifest.get("environment", {})
    a, b = cf_env.get("xgboost"), direct_env.get("xgboost")
    _precondition(checks, "xgboost_version", a == b, f"B1={a!r}; B2={b!r}")
    a, b = cf_env.get("xgboost_USE_FEDERATED"), direct_env.get("xgboost_USE_FEDERATED")
    _precondition(checks, "xgboost_USE_FEDERATED", a is True and b is True, f"B1={a!r}; B2={b!r}")
    cf_seed = cf_manifest.get("config", {}).get("seed")
    direct_seed = direct_manifest.get("config", {}).get("seed")
    if cf_seed is None or direct_seed is None:
        _precondition(checks, "seed", True, "not recorded in both runs")
    else:
        _precondition(checks, "seed", cf_seed == direct_seed, f"B1={cf_seed!r}; B2={direct_seed!r}")

    recomputed_cf, recomputed_direct = _recompute(cf_pred), _recompute(direct_pred)
    stored_cf, stored_direct = _json(cf_dir / "metrics.json"), _json(direct_dir / "metrics.json")
    recompute_check: dict[str, dict] = {}
    for label, recomputed, stored in (
        ("cf_fsd", recomputed_cf, stored_cf), ("direct", recomputed_direct, stored_direct)
    ):
        discrepancies = _numeric_discrepancies(recomputed, stored)
        maximum = max((value for _, value in discrepancies), default=0.0)
        mismatch_paths = [path for path, value in discrepancies if value > 1e-9]
        recompute_check[label] = {
            "max_abs_discrepancy": maximum if np.isfinite(maximum) else None,
            "passed": bool(maximum <= 1e-9), "mismatch_paths": mismatch_paths[:20],
        }

    rows: list[dict] = []
    for metric, higher in (("auprc", True), ("auroc", True), ("brier", False)):
        rows.append(_metric_row("overall", metric, recomputed_direct["test_latent"][metric],
                                recomputed_cf["test_latent"][metric], higher))
    for budget in ("1pct", "5pct"):
        for metric in ("precision", "recall", "f1"):
            rows.append(_metric_row(f"top{budget}", metric,
                                    recomputed_direct["test_topk"][budget][metric],
                                    recomputed_cf["test_topk"][budget][metric], True))
        rows.append(_metric_row(f"top{budget}", "capture", recomputed_direct["capture"][budget],
                                recomputed_cf["capture"][budget], True))
    for state in STATES:
        for metric, higher in (("auprc", True), ("auroc", True), ("brier", False),
                               ("capture_5pct", True)):
            rows.append(_metric_row(
                f"state_{state}", metric,
                recomputed_direct["test_clients"]["by_client"][state][metric],
                recomputed_cf["test_clients"]["by_client"][state][metric], higher,
            ))
    for family in ("auprc", "capture_5pct"):
        for aggregate in ("mean", "worst", "std", "range"):
            higher = aggregate not in ("std", "range")
            rows.append(_metric_row(
                f"federation_{family}", aggregate,
                recomputed_direct["test_clients"][family][aggregate],
                recomputed_cf["test_clients"][family][aggregate], higher,
            ))

    cf_jobs, direct_jobs, job_sources = _job_counts(
        cf_dir, direct_dir, cf_manifest, direct_manifest
    )
    cf_model = cf_dir / "models" / "student.json"
    direct_model = direct_dir / "models" / "direct.json"
    cf_t = cf_manifest.get("timings_seconds", {})
    direct_t = direct_manifest.get("timings_seconds", {})
    cost_values = [
        ("federated_jobs", direct_jobs, cf_jobs, False),
        ("training_rows", direct_contract.get("operational_audits_train"),
         cf_contract.get("rows", {}).get("train", 400000), False),
        ("model_bytes", direct_model.stat().st_size, cf_model.stat().st_size, False),
        ("model_sha256", sha256_file(direct_model), sha256_file(cf_model), False),
        ("tree_count", _tree_count(direct_model), _tree_count(cf_model), False),
        ("pipeline_total_s", direct_t.get("total_s"), cf_t.get("total_s"), False),
        ("teachers_s", None, cf_t.get("teachers_s"), False),
        ("student_s", None, cf_t.get("student_s"), False),
        ("train_s", direct_t.get("train_s"), None, False),
    ]
    for metric, direct_value, cf_value, higher in cost_values:
        rows.append(_metric_row("cost", metric, direct_value, cf_value, higher))
    direct_total, cf_total = direct_t.get("total_s"), cf_t.get("total_s")
    ratio = None if direct_total in (None, 0) or cf_total is None else cf_total / direct_total
    rows.append(_metric_row("cost", "pipeline_total_ratio_cf_over_direct", 1.0, ratio, False))

    paired: dict[str, dict] = {}
    aligned = _aligned_direct(cf_pred, direct_pred)
    if aligned is not None:
        for label, mask, state_reps in [
            ("overall", np.ones(len(cf_pred), dtype=bool), reps),
            *[(state, cf_pred["state"].astype(str).eq(state).to_numpy(), min(reps, 300))
              for state in STATES],
        ]:
            boot = clustered_ap_difference(
                ids=cf_pred.loc[mask, "tax_unit_id"].to_numpy(),
                y=cf_pred.loc[mask, "latent_positive_gap"].to_numpy(),
                score_a=cf_pred.loc[mask, "score"].to_numpy(),
                score_b=aligned.loc[mask, "score"].to_numpy(),
                weight=cf_pred.loc[mask, "panel_weight"].to_numpy(),
                reps=state_reps, seed=seed,
            )
            boot["ci_excludes_zero"] = bool(boot["lo"] > 0 or boot["hi"] < 0)
            paired[label] = boot
    else:
        paired["error"] = {"detail": "test keys could not be aligned uniquely"}

    comparable = all(row["passed"] for row in checks) and all(
        check["passed"] for check in recompute_check.values()
    )
    return {
        "cf_run": str(cf_dir.resolve()), "direct_run": str(direct_dir.resolve()),
        "comparable": comparable, "preconditions": checks,
        "recompute_check": recompute_check, "rows": rows,
        "paired_bootstrap_auprc_difference_cf_fsd_minus_direct": paired,
        "cost": {"federated_jobs_source": job_sources},
        "bootstrap_seed": seed,
    }


def write_outputs(result: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    for input_key in ("cf_run", "direct_run"):
        if input_key in result and _inside(out, Path(result[input_key])):
            raise ValueError(f"refusing to write output inside {input_key}")
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "direct_vs_cf_fsd_comparison.json"
    csv_path = out / "direct_vs_cf_fsd_comparison.csv"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["rows"])
    return json_path, csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cf-run", required=True, type=Path)
    parser.add_argument("--direct-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260819)
    args = parser.parse_args(argv)
    if _inside(args.out, args.cf_run) or _inside(args.out, args.direct_run):
        parser.error("OUT_DIR must not be inside either input run directory")
    result = compare(args.cf_run, args.direct_run, args.reps, args.seed)
    write_outputs(result, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
