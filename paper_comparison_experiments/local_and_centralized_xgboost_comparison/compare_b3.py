"""Read-only comparison of B1 CF-FSD, B2 Direct, and B3 local/central XGBoost."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from taxsyn_fl.bootstrap import clustered_ap_difference
from taxsyn_fl.metrics import binary_metrics, capture_at_budget, client_report, topk_precision_recall


STATES = ("CA", "FL", "IL", "NY", "TX")
ALL_MODEL_COLUMNS = (
    "model", "scope", "family", "auprc", "auroc", "brier",
    "top1_precision", "top1_recall", "top1_f1", "top5_precision",
    "top5_recall", "top5_f1", "capture_1pct", "capture_5pct",
    "mean_state_auprc", "worst_state_auprc", "state_auprc_std",
    "state_auprc_range", "train_runtime_s", "pipeline_runtime_s",
    "model_bytes", "training_rows", "federated_jobs",
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _check(rows: list[dict], name: str, passed: bool, detail: str) -> None:
    rows.append({"name": name, "passed": bool(passed), "detail": detail})


def _contract(run: Path, manifest: dict) -> dict:
    path = run / "data_contract.json"
    return _json(path) if path.exists() else dict(manifest.get("data_contract", {}))


def _global_metrics(frame: pd.DataFrame) -> dict:
    y = frame["latent_positive_gap"].to_numpy()
    # Deliberately retain the stored score dtype.  Casting float32 scores to float64 changes
    # Brier arithmetic at roughly 1e-9 and makes a strict persisted-metric check misleading.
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
            y, score, frame["client_id"].astype(str).to_numpy(), weight, gap
        ),
    }


def _local_metrics(frame: pd.DataFrame) -> dict:
    clients = frame["client_id"].astype(str).to_numpy()
    y = frame["latent_positive_gap"].to_numpy()
    weight = frame["panel_weight"].to_numpy(float)
    gap = frame["true_tax_gap_amount"].to_numpy(float)
    own, cross_ap, cross_roc = {}, {}, {}
    for train_state in STATES:
        score = frame[f"score_{train_state}"].to_numpy()
        cross_ap[train_state], cross_roc[train_state] = {}, {}
        for test_state in STATES:
            selected = clients == test_state
            metrics = binary_metrics(y[selected], score[selected], weight[selected])
            cross_ap[train_state][test_state] = metrics["auprc"]
            cross_roc[train_state][test_state] = metrics["auroc"]
        selected = clients == train_state
        bm = binary_metrics(y[selected], score[selected], weight[selected])
        own[train_state] = {
            "rows": int(selected.sum()), "positives": int(y[selected].sum()), **bm,
            "top1pct": topk_precision_recall(y[selected], score[selected], weight[selected], .01),
            "top5pct": topk_precision_recall(y[selected], score[selected], weight[selected], .05),
            "capture_1pct": capture_at_budget(gap[selected], score[selected], weight[selected], .01),
            "capture_5pct": capture_at_budget(gap[selected], score[selected], weight[selected], .05),
        }
    def aggregate(key: str) -> dict:
        values = np.asarray([own[state][key] for state in STATES], float)
        return {"mean": float(values.mean()), "worst": float(values.min()),
                "std": float(values.std(ddof=0)), "range": float(values.max() - values.min())}
    return {
        "own_state": own, "aggregate_auprc": aggregate("auprc"),
        "aggregate_capture_5pct": aggregate("capture_5pct"),
        "cross_state_auprc": cross_ap, "cross_state_auroc": cross_roc,
    }


def _numeric_discrepancies(expected: Any, actual: Any, prefix: str = "") -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    if isinstance(expected, dict):
        for key, value in expected.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if not isinstance(actual, dict) or key not in actual:
                out.append((path, float("inf")))
            else:
                out.extend(_numeric_discrepancies(value, actual[key], path))
    elif isinstance(expected, (int, float, np.number)) and not isinstance(expected, (bool, np.bool_)):
        try:
            out.append((prefix, abs(float(expected) - float(actual))))
        except (TypeError, ValueError):
            out.append((prefix, float("inf")))
    return out


def _recompute_record(expected: dict, stored: dict) -> dict:
    differences = _numeric_discrepancies(expected, stored)
    maximum = max((difference for _, difference in differences), default=0.0)
    return {
        "max_abs_discrepancy": maximum if np.isfinite(maximum) else None,
        "passed": bool(maximum <= 1e-9),
        "mismatch_paths": [path for path, value in differences if value > 1e-9][:20],
    }


def _global_row(model: str, family: str, metrics: dict, *, train_runtime: Any,
                pipeline_runtime: Any, model_bytes: int, training_rows: Any,
                jobs: int) -> dict:
    test, top, capture, states = (metrics["test_latent"], metrics["test_topk"],
                                  metrics["capture"], metrics["test_clients"]["auprc"])
    return {
        "model": model, "scope": "pooled_test", "family": family,
        "auprc": test["auprc"], "auroc": test["auroc"], "brier": test["brier"],
        "top1_precision": top["1pct"]["precision"], "top1_recall": top["1pct"]["recall"],
        "top1_f1": top["1pct"]["f1"], "top5_precision": top["5pct"]["precision"],
        "top5_recall": top["5pct"]["recall"], "top5_f1": top["5pct"]["f1"],
        "capture_1pct": capture["1pct"], "capture_5pct": capture["5pct"],
        "mean_state_auprc": states["mean"], "worst_state_auprc": states["worst"],
        "state_auprc_std": states["std"], "state_auprc_range": states["range"],
        "train_runtime_s": train_runtime, "pipeline_runtime_s": pipeline_runtime,
        "model_bytes": model_bytes, "training_rows": training_rows, "federated_jobs": jobs,
    }


def _bootstrap(frame: pd.DataFrame, score_a: np.ndarray, score_b: np.ndarray,
               reps: int, seed: int) -> dict:
    result = clustered_ap_difference(
        frame["tax_unit_id"].to_numpy(), frame["latent_positive_gap"].to_numpy(),
        score_a, score_b, frame["panel_weight"].to_numpy(), reps=reps, seed=seed,
    )
    result["ci_excludes_zero"] = bool(result["lo"] > 0 or result["hi"] < 0)
    return result


def _add_bootstrap(row: dict, prefix: str, result: dict) -> None:
    for key in ("mean", "lo", "hi", "ci_excludes_zero", "reps"):
        row[f"bootstrap_{prefix}_{key}"] = result[key]


def _winner(rows: list[dict], column: str, lower: bool = False) -> dict:
    candidates = [(row["model"], float(row[column])) for row in rows]
    ordered = sorted(candidates, key=lambda item: item[1], reverse=not lower)
    margin = (ordered[1][1] - ordered[0][1]) if lower else (ordered[0][1] - ordered[1][1])
    return {"model": ordered[0][0], "value": ordered[0][1], "margin_to_second": float(margin)}


def _gap_row(metric: str, direct: float, cf: float, central: float,
             local_mean: float | None = None) -> dict:
    denominator = central - direct
    valid = abs(denominator) >= 1e-12 and central >= direct
    row = {"metric": metric, "gap_central_minus_direct": denominator,
           "gap_central_minus_cf": central - cf, "cf_minus_direct": cf - direct,
           "fraction_of_direct_gap_closed_by_cf": (cf - direct) / denominator if valid else None,
           "fraction_note": None if valid else "undefined: central-direct is near zero or central < direct",
           "closure_vs_local_mean_direct": None, "closure_vs_local_mean_cf": None}
    if metric == "mean_state_auprc" and local_mean is not None:
        local_denominator = central - local_mean
        if abs(local_denominator) >= 1e-12:
            row["closure_vs_local_mean_direct"] = (direct - local_mean) / local_denominator
            row["closure_vs_local_mean_cf"] = (cf - local_mean) / local_denominator
        else:
            row["closure_vs_local_mean_note"] = "undefined: central-local mean is near zero"
    return row


def compare(b1_run: str | Path, b2_run: str | Path, b3_run: str | Path,
            reps: int = 500, seed: int = 20260819) -> dict:
    """Recompute and compare all three completed runs without mutating them."""
    if reps <= 0:
        raise ValueError("reps must be positive")
    b1, b2, b3 = map(Path, (b1_run, b2_run, b3_run))
    manifests = {name: _json(path / "run_manifest.json") for name, path in
                 (("b1", b1), ("b2", b2), ("b3", b3))}
    contracts = {name: _contract(path, manifests[name]) for name, path in
                 (("b1", b1), ("b2", b2), ("b3", b3))}
    predictions = {
        "b1": pd.read_parquet(b1 / "test_predictions.parquet"),
        "b2": pd.read_parquet(b2 / "test_predictions.parquet"),
        "central": pd.read_parquet(b3 / "centralized_test_predictions.parquet"),
        "local": pd.read_parquet(b3 / "local_scores_test.parquet"),
    }

    checks: list[dict] = []
    for field in ("release_id", "rows", "feature_count", "clients",
                  "operational_audits_train", "operational_audit_positives_train"):
        values = [contracts[name].get(field) for name in ("b1", "b2", "b3")]
        _check(checks, field, all(value is not None for value in values) and values[0] == values[1] == values[2],
               f"B1={values[0]!r}; B2={values[1]!r}; B3={values[2]!r}")
    key_frames = [predictions[name][["tax_unit_id", "tax_year"]].reset_index(drop=True)
                  for name in ("b1", "b2", "central", "local")]
    key_equal = all(key_frames[0].equals(frame) for frame in key_frames[1:])
    _check(checks, "test_key_order", key_equal,
           "identical ordered (tax_unit_id,tax_year) keys across four prediction files")
    versions = [manifests[name].get("environment", {}).get("xgboost")
                for name in ("b1", "b2", "b3")]
    _check(checks, "xgboost_version", all(value is not None for value in versions)
           and versions[0] == versions[1] == versions[2],
           f"B1={versions[0]!r}; B2={versions[1]!r}; B3={versions[2]!r}")
    seeds = [manifests[name].get("config", {}).get("seed") for name in ("b1", "b2", "b3")]
    _check(checks, "seed", all(value is not None for value in seeds)
           and seeds[0] == seeds[1] == seeds[2],
           f"B1={seeds[0]!r}; B2={seeds[1]!r}; B3={seeds[2]!r}")
    contract_passed = contracts["b3"].get("contract_check", {}).get("passed") is True
    _check(checks, "b3_contract_check", contract_passed,
           repr(contracts["b3"].get("contract_check")))
    for field in ("train_keys_sha256", "test_keys_sha256"):
        a, b = contracts["b2"].get(field), contracts["b3"].get(field)
        _check(checks, f"b2_b3_{field}", a is not None and a == b, f"B2={a!r}; B3={b!r}")

    computed = {"b1": _global_metrics(predictions["b1"]),
                "b2": _global_metrics(predictions["b2"]),
                "central": _global_metrics(predictions["central"]),
                "local": _local_metrics(predictions["local"])}
    stored = {"b1": _json(b1 / "metrics.json"), "b2": _json(b2 / "metrics.json"),
              "b3": _json(b3 / "metrics.json")}
    recompute = {
        "b1_cf_fsd": _recompute_record(computed["b1"], stored["b1"]),
        "b2_direct": _recompute_record(computed["b2"], stored["b2"]),
        "b3_centralized": _recompute_record(computed["central"], stored["b3"].get("centralized", {})),
        "b3_local": _recompute_record(computed["local"], stored["b3"].get("local", {})),
    }

    b1_t, b2_t, b3_t = (manifests[name].get("timings_seconds", {}) for name in ("b1", "b2", "b3"))
    summary = _json(b3 / "training_summary.json")
    local_rows: list[dict] = []
    for state in STATES:
        own, record = computed["local"]["own_state"][state], summary["models"][state]
        row = {column: None for column in ALL_MODEL_COLUMNS}
        row.update({
            "model": f"L_XGB_{state}", "scope": "own_state", "family": "local",
            "auprc": own["auprc"], "auroc": own["auroc"], "brier": own["brier"],
            "top1_precision": own["top1pct"]["precision"],
            "top1_recall": own["top1pct"]["recall"], "top1_f1": own["top1pct"]["f1"],
            "top5_precision": own["top5pct"]["precision"],
            "top5_recall": own["top5pct"]["recall"], "top5_f1": own["top5pct"]["f1"],
            "capture_1pct": own["capture_1pct"], "capture_5pct": own["capture_5pct"],
            "train_runtime_s": record.get("train_seconds"),
            "model_bytes": record.get("model_bytes"), "training_rows": record.get("training_rows"),
            "federated_jobs": 0,
        })
        local_rows.append(row)
    aggregate = {column: None for column in ALL_MODEL_COLUMNS}
    agg_ap = computed["local"]["aggregate_auprc"]
    aggregate.update({"model": "L_XGB (5 own-state models)",
                      "scope": "aggregate_of_own_state", "family": "local",
                      "mean_state_auprc": agg_ap["mean"], "worst_state_auprc": agg_ap["worst"],
                      "state_auprc_std": agg_ap["std"], "state_auprc_range": agg_ap["range"],
                      "train_runtime_s": b3_t.get("local_train_total_s"),
                      "model_bytes": sum(int(summary["models"][s]["model_bytes"]) for s in STATES),
                      "training_rows": sum(int(summary["models"][s]["training_rows"]) for s in STATES),
                      "federated_jobs": 0})
    direct_training = _json(b2 / "direct_training.json")
    globals_ = [
        _global_row("G_XGB_DIRECT", "federated", computed["b2"], train_runtime=b2_t.get("train_s"),
                    pipeline_runtime=b2_t.get("total_s"), model_bytes=(b2 / "models/direct.json").stat().st_size,
                    training_rows=contracts["b2"].get("operational_audits_train"), jobs=1),
        _global_row("G_XGB_CF_FSD", "federated", computed["b1"], train_runtime=b1_t.get("student_s"),
                    pipeline_runtime=b1_t.get("total_s"), model_bytes=(b1 / "models/student.json").stat().st_size,
                    training_rows=contracts["b1"].get("rows", {}).get("train"),
                    jobs=(len(_json(b1 / "teachers.json")) + 1) if (b1 / "teachers.json").exists() else 6),
        _global_row("C_XGB", "centralized", computed["central"], train_runtime=b3_t.get("central_train_s"),
                    pipeline_runtime=b3_t.get("total_s"), model_bytes=(b3 / "models/centralized.json").stat().st_size,
                    training_rows=summary["models"]["centralized"].get("training_rows"), jobs=0),
    ]
    all_models = local_rows + [aggregate] + globals_

    per_state = []
    global_frames = {"direct": predictions["b2"], "cf": predictions["b1"],
                     "central": predictions["central"]}
    for state in STATES:
        mask = predictions["local"]["client_id"].astype(str).eq(state).to_numpy()
        local_part = predictions["local"].loc[mask]
        values = {"local": computed["local"]["own_state"][state]}
        for name in ("direct", "cf", "central"):
            values[name] = computed[{"direct": "b2", "cf": "b1", "central": "central"}[name]][
                "test_clients"]["by_client"][state]
        row = {"state": state}
        for name in ("local", "direct", "cf", "central"):
            for metric in ("auprc", "auroc", "capture_5pct"):
                row[f"{name}_{metric}"] = values[name][metric]
        pairs = (("direct_minus_local", "direct", "local"), ("cf_minus_local", "cf", "local"),
                 ("central_minus_local", "central", "local"),
                 ("central_minus_direct", "central", "direct"),
                 ("central_minus_cf", "central", "cf"), ("cf_minus_direct", "cf", "direct"))
        for label, left, right in pairs:
            row[f"delta_{label}_auprc"] = values[left]["auprc"] - values[right]["auprc"]
        scores = {"local": local_part[f"score_{state}"].to_numpy(),
                  **{name: frame.loc[mask, "score"].to_numpy() for name, frame in global_frames.items()}}
        for label, left, right in (("direct_minus_local", "direct", "local"),
                                   ("cf_minus_local", "cf", "local"),
                                   ("central_minus_direct", "central", "direct"),
                                   ("central_minus_cf", "central", "cf")):
            _add_bootstrap(row, label, _bootstrap(local_part, scores[left], scores[right],
                                                  min(reps, 300), seed))
        per_state.append(row)

    base = predictions["local"]
    overall_bootstrap = {}
    for label, left, right in (("central_minus_direct", "central", "direct"),
                               ("central_minus_cf", "central", "cf"),
                               ("cf_minus_direct", "cf", "direct")):
        overall_bootstrap[label] = _bootstrap(
            base, global_frames[left]["score"].to_numpy(), global_frames[right]["score"].to_numpy(),
            reps, seed,
        )

    cross_state = []
    for metric, tree in (("auprc", computed["local"]["cross_state_auprc"]),
                         ("auroc", computed["local"]["cross_state_auroc"])):
        for state in STATES:
            cross_state.append({"metric": metric, "train_state": state,
                                **{test: tree[state][test] for test in STATES}})
        for label, key in (("Direct", "b2"), ("CF-FSD", "b1"), ("Centralized", "central")):
            cross_state.append({"metric": metric, "train_state": label,
                                **{test: computed[key]["test_clients"]["by_client"][test][metric]
                                   for test in STATES}})

    by_model = {row["model"]: row for row in globals_}
    direct, cf, central = (by_model[name] for name in ("G_XGB_DIRECT", "G_XGB_CF_FSD", "C_XGB"))
    gap_analysis = []
    for metric in ("auprc", "auroc", "capture_5pct", "mean_state_auprc", "worst_state_auprc"):
        gap_analysis.append(_gap_row(
            metric, direct[metric], cf[metric], central[metric],
            agg_ap["mean"] if metric == "mean_state_auprc" else None,
        ))

    criteria = {
        "overall_auprc": ("auprc", False), "overall_auroc": ("auroc", False),
        "lowest_brier": ("brier", True), "top1_precision": ("top1_precision", False),
        "top5_f1": ("top5_f1", False), "capture_at_1pct": ("capture_1pct", False),
        "capture_at_5pct": ("capture_5pct", False),
        "mean_state_auprc": ("mean_state_auprc", False),
        "worst_state_auprc": ("worst_state_auprc", False),
        "lowest_state_std": ("state_auprc_std", True),
        "lowest_state_range": ("state_auprc_range", True),
    }
    winners = {name: _winner(globals_, column, lower) for name, (column, lower) in criteria.items()}
    costs = {
        "runtimes_seconds": {"b1_total_s": b1_t.get("total_s"), "b2_total_s": b2_t.get("total_s"),
            "b2_train_s": b2_t.get("train_s"), "b3_local_train_total_s": b3_t.get("local_train_total_s"),
            "b3_local_train_seconds": {s: summary["models"][s].get("train_seconds") for s in STATES},
            "b3_central_train_s": b3_t.get("central_train_s"), "b3_total_s": b3_t.get("total_s")},
        "model_bytes": {row["model"]: row["model_bytes"] for row in all_models},
        "training_rows": {row["model"]: row["training_rows"] for row in all_models},
        "federated_jobs": {row["model"]: row["federated_jobs"] for row in all_models},
        "direct_training_record_present": bool(direct_training),
    }
    comparable = all(item["passed"] for item in checks) and all(
        item["passed"] for item in recompute.values())
    return {
        "b1_run": str(b1.resolve()), "b2_run": str(b2.resolve()), "b3_run": str(b3.resolve()),
        "comparable": comparable, "preconditions": checks, "recompute_check": recompute,
        "all_models": all_models, "per_state": per_state, "cross_state_matrix": cross_state,
        "gap_analysis": gap_analysis, "overall_bootstrap": overall_bootstrap,
        "criterion_winners": winners, "cost": costs, "bootstrap_seed": seed, "bootstrap_reps": reps,
    }


def write_outputs(result: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    for key in ("b1_run", "b2_run", "b3_run"):
        if _inside(out, Path(result[key])):
            raise ValueError(f"refusing to write output inside {key}")
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / "b3_comparison.json", "all_models": out / "b3_all_models.csv",
        "per_state": out / "b3_per_state.csv", "cross_state_matrix": out / "b3_cross_state_matrix.csv",
        "gap_analysis": out / "b3_gap_analysis.csv",
    }
    paths["json"].write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(result["all_models"], columns=ALL_MODEL_COLUMNS).to_csv(paths["all_models"], index=False)
    pd.DataFrame(result["per_state"]).to_csv(paths["per_state"], index=False)
    pd.DataFrame(result["cross_state_matrix"]).to_csv(paths["cross_state_matrix"], index=False)
    pd.DataFrame(result["gap_analysis"]).to_csv(paths["gap_analysis"], index=False)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-run", required=True, type=Path)
    parser.add_argument("--b2-run", required=True, type=Path)
    parser.add_argument("--b3-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260819)
    args = parser.parse_args(argv)
    if any(_inside(args.out, path) for path in (args.b1_run, args.b2_run, args.b3_run)):
        parser.error("OUT_DIR must not be inside any input run directory")
    write_outputs(compare(args.b1_run, args.b2_run, args.b3_run, args.reps, args.seed), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
