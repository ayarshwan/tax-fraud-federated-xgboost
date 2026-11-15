"""Aggregate Phase B3.5 multi-seed XGBoost results without modifying inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

import pandas as pd


STATES = ("CA", "FL", "IL", "NY", "TX")
POOLED_MODELS = ("G_XGB_DIRECT", "G_XGB_CF_FSD", "C_XGB")
LOCAL_AGGREGATE = "L_XGB (own-state mean over 5 states)"
BASE_METRICS = (
    "auprc", "auroc", "brier", "top1_precision", "top1_recall", "top1_f1",
    "top5_precision", "top5_recall", "top5_f1", "capture_1pct", "capture_5pct",
    "mean_state_auprc", "worst_state_auprc", "state_auprc_std", "state_auprc_range",
)
STATE_METRICS = tuple(f"auprc_{state}" for state in STATES)
RESULT_METRICS = BASE_METRICS + STATE_METRICS + (
    "runtime_s", "pipeline_runtime_s", "federated_jobs", "model_bytes",
)
RESULT_COLUMNS = ("seed", "model", "scope") + RESULT_METRICS
PAIRED_METRICS = BASE_METRICS + STATE_METRICS
RANK_METRICS = (
    "auprc", "auroc", "brier", "top1_precision", "top5_f1", "capture_1pct",
    "capture_5pct", "mean_state_auprc", "worst_state_auprc", "state_auprc_std",
    "state_auprc_range",
)
LOWER_IS_BETTER = {"brier", "state_auprc_std", "state_auprc_range"}
EXPECTED_METHODS = ("direct", "cf_fsd", "local_central")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _clean(value: Any) -> Any:
    """Convert pandas/numpy missing and scalar values to strict-JSON values."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_clean(value), indent=2, allow_nan=False), encoding="utf-8")


def _manifest_time(run: Path, key: str = "total_s") -> float | None:
    path = run / "run_manifest.json"
    return _json(path).get("timings_seconds", {}).get(key) if path.exists() else None


def _empty_row(seed: int, model: str, scope: str) -> dict:
    row = {column: None for column in RESULT_COLUMNS}
    row.update(seed=seed, model=model, scope=scope)
    return row


def _fill_metrics(row: dict, metrics: dict) -> None:
    latent, topk, capture = metrics["test_latent"], metrics["test_topk"], metrics["capture"]
    clients = metrics["test_clients"]
    row.update(
        auprc=latent.get("auprc"), auroc=latent.get("auroc"), brier=latent.get("brier"),
        top1_precision=topk["1pct"].get("precision"), top1_recall=topk["1pct"].get("recall"),
        top1_f1=topk["1pct"].get("f1"), top5_precision=topk["5pct"].get("precision"),
        top5_recall=topk["5pct"].get("recall"), top5_f1=topk["5pct"].get("f1"),
        capture_1pct=capture.get("1pct"), capture_5pct=capture.get("5pct"),
    )
    ap = clients.get("auprc", {})
    row.update(mean_state_auprc=ap.get("mean"), worst_state_auprc=ap.get("worst"),
               state_auprc_std=ap.get("std"), state_auprc_range=ap.get("range"))
    by_client = clients.get("by_client", {})
    for state in STATES:
        row[f"auprc_{state}"] = by_client.get(state, {}).get("auprc")


def _pooled_row(seed: int, model: str, run: Path, metrics: dict, *, jobs: int,
                model_path: Path, runtime: float | None, pipeline_runtime: float | None) -> dict:
    row = _empty_row(seed, model, "pooled")
    _fill_metrics(row, metrics)
    row.update(runtime_s=runtime, pipeline_runtime_s=pipeline_runtime, federated_jobs=jobs,
               model_bytes=model_path.stat().st_size if model_path.exists() else None)
    return row


def _seed_rows(seed: int, root: Path) -> tuple[list[dict], dict]:
    direct, cf, b3 = root / "direct", root / "cf_fsd", root / "b3"
    dm, fm, bm = _json(direct / "metrics.json"), _json(cf / "metrics.json"), _json(b3 / "metrics.json")
    summary = _json(b3 / "training_summary.json")
    b3_manifest_total = _manifest_time(b3)
    rows = [
        _pooled_row(seed, "G_XGB_DIRECT", direct, dm, jobs=1,
                    model_path=direct / "models/direct.json", runtime=_manifest_time(direct),
                    pipeline_runtime=_manifest_time(direct)),
        _pooled_row(seed, "G_XGB_CF_FSD", cf, fm, jobs=6,
                    model_path=cf / "models/student.json", runtime=_manifest_time(cf),
                    pipeline_runtime=_manifest_time(cf)),
    ]
    central = bm["centralized"]
    central_record = summary["models"]["centralized"]
    rows.append(_pooled_row(seed, "C_XGB", b3, central, jobs=0,
                            model_path=b3 / "models/centralized.json",
                            runtime=central_record.get("train_seconds"),
                            pipeline_runtime=b3_manifest_total))
    rows[-1]["model_bytes"] = central_record.get("model_bytes")
    own = bm["local"]["own_state"]
    for state in STATES:
        values, record = own[state], summary["models"][state]
        row = _empty_row(seed, f"L_XGB_{state}", "own_state")
        row.update(
            auprc=values.get("auprc"), auroc=values.get("auroc"), brier=values.get("brier"),
            top1_precision=values["top1pct"].get("precision"),
            top1_recall=values["top1pct"].get("recall"), top1_f1=values["top1pct"].get("f1"),
            top5_precision=values["top5pct"].get("precision"),
            top5_recall=values["top5pct"].get("recall"), top5_f1=values["top5pct"].get("f1"),
            capture_1pct=values.get("capture_1pct"), capture_5pct=values.get("capture_5pct"),
            runtime_s=record.get("train_seconds"), federated_jobs=0,
            model_bytes=record.get("model_bytes"),
        )
        rows.append(row)
    return rows, bm["local"]["aggregate_auprc"]


def _numbers(values: Iterable[Any]) -> list[float]:
    return [float(v) for v in values if v is not None and not pd.isna(v)]


def _stats(values: Iterable[Any]) -> dict:
    vals = _numbers(values)
    sd = stdev(vals) if len(vals) > 1 else None
    avg = mean(vals) if vals else None
    return {
        "n": len(vals), "mean": avg, "std": sd, "min": min(vals) if vals else None,
        "max": max(vals) if vals else None,
        "mean +/- std": None if avg is None else f"{avg:.6g} +/- {'null' if sd is None else f'{sd:.6g}'}",
    }


def _summary_rows(rows: list[dict], local_aggregates: dict[int, dict]) -> list[dict]:
    out = []
    model_names = list(POOLED_MODELS) + [f"L_XGB_{s}" for s in STATES]
    for model in model_names:
        selected = [row for row in rows if row["model"] == model]
        metrics = BASE_METRICS[:11] + ("runtime_s", "pipeline_runtime_s", "federated_jobs", "model_bytes")
        if model in POOLED_MODELS:
            metrics = RESULT_METRICS
        for metric in metrics:
            stats = _stats(row.get(metric) for row in selected)
            if stats["n"]:
                out.append({"model": model, "scope": selected[0]["scope"] if selected else None,
                            "metric": metric, **stats})
    aggregate_values = {
        "mean_state_auprc": "mean", "worst_state_auprc": "worst",
        "state_auprc_std": "std", "state_auprc_range": "range",
    }
    for metric, key in aggregate_values.items():
        out.append({"model": LOCAL_AGGREGATE, "scope": "aggregate_of_own_state_auprcs",
                    "metric": metric, **_stats(v.get(key) for v in local_aggregates.values())})
    return out


def _paired(rows: list[dict], left: str, right: str,
            requested_seeds: Iterable[int] | None = None) -> dict:
    lookup = {(row["seed"], row["model"]): row for row in rows}
    seeds = (sorted(int(seed) for seed in requested_seeds) if requested_seeds is not None else
             sorted({seed for seed, model in lookup if model == left} |
                    {seed for seed, model in lookup if model == right}))
    per_seed = []
    for seed in seeds:
        item = {"row_type": "seed", "seed": seed, "comparison": f"{left} minus {right}"}
        for metric in PAIRED_METRICS:
            a, b = lookup.get((seed, left), {}).get(metric), lookup.get((seed, right), {}).get(metric)
            item[metric] = None if a is None or b is None else float(a) - float(b)
        per_seed.append(item)
    summaries = []
    for metric in PAIRED_METRICS:
        vals = _numbers(item[metric] for item in per_seed)
        stats = _stats(vals)
        lower = metric in LOWER_IS_BETTER
        ties = sum(abs(v) < 1e-12 for v in vals)
        left_better = sum((v < -1e-12) if lower else (v > 1e-12) for v in vals)
        right_better = len(vals) - left_better - ties
        positive = sum(v > 1e-12 for v in vals)
        summaries.append({
            "row_type": "summary", "comparison": f"{left} minus {right}", "metric": metric,
            "mean": stats["mean"], "std": stats["std"], "min": stats["min"], "max": stats["max"],
            "n_seeds": len(seeds), "n_available": len(vals),
            "n_cf_better": left_better, "n_direct_better": right_better,
            "n_ties": ties, "n_left_better": left_better, "n_right_better": right_better,
            "sign_summary": f"{positive}/{len(seeds)} seeds positive",
        })
    return {"comparison": f"{left} minus {right}", "seed_differences": per_seed, "summary": summaries}


def _local_stability(rows: list[dict], requested_seeds: Iterable[int] | None = None) -> list[dict]:
    lookup = {(r["seed"], r["model"]): r for r in rows}
    seeds = (sorted(int(seed) for seed in requested_seeds) if requested_seeds is not None else
             sorted({r["seed"] for r in rows if r["model"] == "G_XGB_DIRECT"}))
    out = []
    for state in STATES:
        local, direct, cf, central, dg, fg = [], [], [], [], [], []
        for seed in seeds:
            required = [(seed, f"L_XGB_{state}"), (seed, "G_XGB_DIRECT"),
                        (seed, "G_XGB_CF_FSD"), (seed, "C_XGB")]
            if not all(key in lookup for key in required):
                continue
            lv = lookup[seed, f"L_XGB_{state}"]["auprc"]
            dv = lookup[seed, "G_XGB_DIRECT"][f"auprc_{state}"]
            fv = lookup[seed, "G_XGB_CF_FSD"][f"auprc_{state}"]
            cv = lookup[seed, "C_XGB"][f"auprc_{state}"]
            if None in (lv, dv, fv, cv):
                continue
            local.append(lv); direct.append(dv); cf.append(fv); central.append(cv)
            dg.append(dv - lv); fg.append(fv - lv)
        available, denominator = len(local), len(seeds)
        dw, fw = sum(v > 1e-12 for v in dg), sum(v > 1e-12 for v in fg)
        out.append({
            "state": state, "n_seeds": denominator, "n_available": available,
            "local_mean": _stats(local)["mean"], "local_std": _stats(local)["std"],
            "direct_mean": _stats(direct)["mean"], "direct_std": _stats(direct)["std"],
            "cf_fsd_mean": _stats(cf)["mean"], "cf_fsd_std": _stats(cf)["std"],
            "centralized_mean": _stats(central)["mean"], "centralized_std": _stats(central)["std"],
            "mean_gain_direct_local": _stats(dg)["mean"], "mean_gain_cf_local": _stats(fg)["mean"],
            "min_gain_direct_local": min(dg) if dg else None,
            "min_gain_cf_local": min(fg) if fg else None,
            "direct_wins": f"{dw}/{available}", "cf_wins": f"{fw}/{available}",  # k of seeds WITH data; missing seeds are in seed_status
            "changes_across_seeds": bool(available and
                                           (0 < dw < available or 0 < fw < available)),
        })
    return out


def _rank_stability(rows: list[dict], requested_seeds: Iterable[int] | None = None) -> list[dict]:
    lookup = {(r["seed"], r["model"]): r for r in rows}
    seeds = (sorted(int(seed) for seed in requested_seeds) if requested_seeds is not None else
             sorted({r["seed"] for r in rows if r["model"] in POOLED_MODELS}))
    out = []
    for metric in RANK_METRICS:
        ranked = []
        for seed in seeds:
            candidates = [(m, lookup.get((seed, m), {}).get(metric)) for m in POOLED_MODELS]
            if any(v is None for _, v in candidates):
                ranked.append((seed, None, None))
                continue
            ordered = [m for m, _ in sorted(candidates, key=lambda x: (x[1], x[0]),
                                             reverse=metric not in LOWER_IS_BETTER)]
            ranked.append((seed, " > ".join(ordered), ordered[0]))
        distinct = len({order for _, order, _ in ranked if order is not None})
        counts = {model: sum(best == model for _, _, best in ranked) for model in POOLED_MODELS}
        for seed, ordering, _ in ranked:
            out.append({"metric": metric, "seed": seed, "ordering_best_first": ordering,
                        "distinct_orderings": distinct, "ranking_reverses": distinct > 1,
                        "n_seeds": len(seeds),
                        "n_available": sum(order is not None for _, order, _ in ranked),
                        **{f"best_count_{model}": counts[model] for model in POOLED_MODELS}})
    return out


def _variability(rows: list[dict], local_stability: list[dict]) -> list[dict]:
    lookup = {(r["seed"], r["model"]): r for r in rows}
    seeds = sorted({s for s, m in lookup if m == "G_XGB_DIRECT"} &
                   {s for s, m in lookup if m == "G_XGB_CF_FSD"})
    out = []
    for metric in PAIRED_METRICS:
        dv = [lookup[s, "G_XGB_DIRECT"].get(metric) for s in seeds]
        fv = [lookup[s, "G_XGB_CF_FSD"].get(metric) for s in seeds]
        pairs = [(f, d) for f, d in zip(fv, dv) if f is not None and d is not None]
        diffs = [f - d for f, d in pairs]
        ds, fs, ps = _stats([d for _, d in pairs]), _stats([f for f, _ in pairs]), _stats(diffs)
        effect = abs(ps["mean"]) if ps["mean"] is not None else None
        out.append({"comparison": "G_XGB_CF_FSD minus G_XGB_DIRECT", "metric": metric,
                    "mean_paired_difference": ps["mean"], "std_paired_difference": ps["std"],
                    "std_cf_fsd": fs["std"], "std_direct": ds["std"],
                    "effect_to_noise": None if not ps["std"] else effect / ps["std"],
                    "training_noise_smaller_than_effect": None if effect is None or fs["std"] is None or ds["std"] is None
                    else fs["std"] < effect and ds["std"] < effect})
    for item in local_stability:
        state = item["state"]
        pairs = []
        for seed in seeds:
            local = lookup.get((seed, f"L_XGB_{state}"), {}).get("auprc")
            direct = lookup.get((seed, "G_XGB_DIRECT"), {}).get(f"auprc_{state}")
            if local is not None and direct is not None:
                pairs.append((direct, local))
        ps, ds, ls = _stats(a - b for a, b in pairs), _stats(a for a, _ in pairs), _stats(b for _, b in pairs)
        effect = abs(ps["mean"]) if ps["mean"] is not None else None
        out.append({"comparison": f"G_XGB_DIRECT minus L_XGB_{state}", "metric": "state_auprc",
                    "state": state, "mean_paired_difference": ps["mean"],
                    "std_paired_difference": ps["std"], "std_direct": ds["std"],
                    "std_local": ls["std"], "effect_to_noise": None if not ps["std"] else effect / ps["std"],
                    "training_noise_smaller_than_effect": None if effect is None or ds["std"] is None or ls["std"] is None
                    else ds["std"] < effect and ls["std"] < effect})
    return out


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _score_difference(left: Path, right: Path, columns: list[str] | None = None) -> float | None:
    if not left.exists() or not right.exists():
        return None
    a, b = pd.read_parquet(left), pd.read_parquet(right)
    if columns is None:
        columns = [c for c in a.columns if c == "score" or c.startswith("score_")]
    columns = [c for c in columns if c in a.columns and c in b.columns]
    if not columns or len(a) != len(b):
        return None
    maximum = 0.0
    for column in columns:
        av, bv = a[column].astype(float), b[column].astype(float)
        if av.isna().any() or bv.isna().any():
            return None
        maximum = max(maximum, float((av - bv).abs().max()) if len(av) else 0.0)
    return maximum


def _equivalence(seed_dir: Path, frozen_b1: Path | None, frozen_b2: Path | None,
                 frozen_b3: Path | None) -> dict:
    records = []
    specs: list[tuple[str, Path, Path, Path | None, Path | None, list[str] | None]] = []
    if frozen_b2:
        specs.append(("G_XGB_DIRECT", seed_dir / "direct/models/direct.json", frozen_b2 / "models/direct.json",
                      seed_dir / "direct/test_predictions.parquet", frozen_b2 / "test_predictions.parquet", ["score"]))
    if frozen_b1:
        for name in ("student", *(f"teacher_fold{i}" for i in range(5))):
            specs.append((name, seed_dir / f"cf_fsd/models/{name}.json", frozen_b1 / f"models/{name}.json",
                          seed_dir / "cf_fsd/test_predictions.parquet", frozen_b1 / "test_predictions.parquet", ["score"]))
    if frozen_b3:
        specs.append(("C_XGB", seed_dir / "b3/models/centralized.json", frozen_b3 / "models/centralized.json",
                      seed_dir / "b3/centralized_test_predictions.parquet",
                      frozen_b3 / "centralized_test_predictions.parquet", ["score"]))
        for state in STATES:
            specs.append((f"L_XGB_{state}", seed_dir / f"b3/models/local_{state}.json",
                          frozen_b3 / f"models/local_{state}.json",
                          seed_dir / "b3/local_scores_test.parquet", frozen_b3 / "local_scores_test.parquet",
                          [f"score_{state}"]))
    for model, current, frozen, current_scores, frozen_scores, columns in specs:
        left_hash, right_hash = _sha256(current), _sha256(frozen)
        byte_equal = left_hash is not None and left_hash == right_hash
        difference = None if byte_equal else _score_difference(current_scores, frozen_scores, columns)
        verdict = "BYTE_IDENTICAL" if byte_equal else ("SCORES_IDENTICAL" if difference == 0.0 else "DIFFERENT")
        records.append({"model": model, "seed_model": str(current), "frozen_model": str(frozen),
                        "seed_sha256": left_hash, "frozen_sha256": right_hash, "byte_equal": byte_equal,
                        "max_abs_score_difference": difference, "verdict": verdict})
    return {"seed": 20260819, "models": records,
            "all_equivalent": bool(records) and all(r["verdict"] != "DIFFERENT" for r in records)}


def _failed_names(method: dict) -> list[str]:
    checks = method.get("failed_checks", []) or []
    return [str(item.get("name", item.get("check", item))) if isinstance(item, dict) else str(item)
            for item in checks]


def _write_csv(path: Path, rows: list[dict], columns: Iterable[str] | None = None) -> None:
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    columns = list(columns)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{key: "" if row.get(key) is None else row.get(key) for key in columns} for row in rows])


def _markdown(summary: list[dict], rows: list[dict], paired: dict, local: list[dict]) -> str:
    lookup = {(r["model"], r["metric"]): r for r in summary}
    lines = ["# Phase B3.5 multi-seed tables", "", "Sample standard deviations use ddof=1.", "",
             "## Pooled-model summary", "", "| Model | Metric | Mean | Std | Min | Max |", "|---|---|---:|---:|---:|---:|"]
    for model in POOLED_MODELS:
        for metric in BASE_METRICS:
            r = lookup.get((model, metric))
            if r:
                lines.append(f"| {model} | {metric} | {r['mean']} | {r['std']} | {r['min']} | {r['max']} |")
    by = {(r["seed"], r["model"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows if r["model"] == "G_XGB_DIRECT"})
    lines += ["", "## Seed-by-seed AUPRC", "", "| Seed | Direct AUPRC | CF-FSD AUPRC | Centralized AUPRC | CF-FSD - Direct |",
              "|---:|---:|---:|---:|---:|"]
    for seed in seeds:
        d, f, c = (by.get((seed, m), {}) for m in POOLED_MODELS)
        diff = None if not d or not f else f.get("auprc") - d.get("auprc")
        lines.append(f"| {seed} | {d.get('auprc')} | {f.get('auprc')} | {c.get('auprc')} | {diff} |")
    lines += ["", "## Paired CF-FSD minus Direct", "", "| Metric | Mean | Std | Min | Max | Better / worse / ties |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in paired["summary"]:
        lines.append(f"| {r['metric']} | {r['mean']} | {r['std']} | {r['min']} | {r['max']} | {r['n_cf_better']} / {r['n_direct_better']} / {r['n_ties']} |")
    lines += ["", "## Local vs federated stability", "", "| State | Local mean ± std | Direct mean ± std | CF-FSD mean ± std | Direct wins | CF wins | Changes |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in local:
        lines.append(f"| {r['state']} | {r['local_mean']} ± {r['local_std']} | {r['direct_mean']} ± {r['direct_std']} | {r['cf_fsd_mean']} ± {r['cf_fsd_std']} | {r['direct_wins']} | {r['cf_wins']} | {r['changes_across_seeds']} |")
    return "\n".join(lines) + "\n"


def aggregate(seeds_dir: str | Path, out_dir: str | Path, seeds: Iterable[int] | None = None,
              sensitivity_report: str | Path | None = None, frozen_b1: str | Path | None = None,
              frozen_b2: str | Path | None = None, frozen_b3: str | Path | None = None) -> dict:
    """Read seed runs, write all B3.5 aggregate artifacts, and return their data."""
    seeds_dir, out = Path(seeds_dir), Path(out_dir)
    frozen = [Path(p) for p in (frozen_b1, frozen_b2, frozen_b3) if p is not None]
    if _inside(out, seeds_dir) or any(_inside(out, path) for path in frozen):
        raise ValueError("OUT_DIR must not be inside SEEDS_DIR or a frozen run directory")
    if seeds is None:
        requested = sorted(int(p.name[5:]) for p in seeds_dir.glob("seed_*" )
                           if p.is_dir() and p.name[5:].isdigit())
    else:
        requested = [int(seed) for seed in seeds]
    status_rows, rows, local_aggregates = [], [], {}
    for seed in requested:
        seed_dir, record_path = seeds_dir / f"seed_{seed}", seeds_dir / f"seed_{seed}/seed_record.json"
        present = seed_dir.is_dir() and record_path.exists()
        record = _json(record_path) if present else {}
        methods = record.get("methods", {})
        method_status = {name: {"status": value.get("status"),
                                "validation_passed": value.get("validation_passed", False),
                                "failed_checks": _failed_names(value)} for name, value in methods.items()}
        def method_valid(value: dict) -> bool:
            passed = value["validation_passed"]
            if isinstance(passed, bool):
                return passed and not value["failed_checks"]
            return bool(passed) and str(value["status"]).upper() == "PASS" and not value["failed_checks"]
        validated = all(name in method_status and method_valid(method_status[name])
                        for name in EXPECTED_METHODS)
        record_ok = str(record.get("status", "")).upper() in {"PASS", "OK"}
        status_rows.append({"seed": seed, "present": present, "record_status": record.get("status"),
                            "methods": method_status, "all_methods_validated": validated,
                            "record_ok": record_ok})
        required = (seed_dir / "direct/metrics.json", seed_dir / "cf_fsd/metrics.json",
                    seed_dir / "b3/metrics.json", seed_dir / "b3/training_summary.json")
        if present and all(path.exists() for path in required):
            seed_rows, local_aggregate = _seed_rows(seed, seed_dir)
            rows.extend(seed_rows); local_aggregates[seed] = local_aggregate
    seed_status = {
        "requested_seeds": requested, "requested_seed_count": len(requested),
        "all_seeds_ok": bool(requested) and all(r["present"] and r["record_ok"] and
                                                 r["all_methods_validated"] for r in status_rows),
        "missing_seeds": [r["seed"] for r in status_rows if not r["present"]],
        "failed_seeds": [r["seed"] for r in status_rows if r["present"] and
                         (not r["record_ok"] or not r["all_methods_validated"])],
        "seeds": status_rows,
    }
    summary = _summary_rows(rows, local_aggregates)
    paired = _paired(rows, "G_XGB_CF_FSD", "G_XGB_DIRECT", requested)
    vs_central = [_paired(rows, "G_XGB_DIRECT", "C_XGB", requested),
                  _paired(rows, "G_XGB_CF_FSD", "C_XGB", requested)]
    local = _local_stability(rows, requested)
    ranks = _rank_stability(rows, requested)
    variability = _variability(rows, local)
    definitions = {
        "across_seed_std": "Sample standard deviation (ddof=1); null when n=1.",
        "missing_or_failed_seeds": "All requested seeds remain in seed-status denominators and are explicitly listed; metric n counts available numeric observations.",
        "local_aggregate": "L_XGB aggregate values summarize five own-state AUPRCs per seed and are not pooled predictions.",
        "paired_direction": "Differences are left minus right; lower is better for brier, state_auprc_std, and state_auprc_range, higher otherwise.",
    }
    result = {"definitions": definitions, "seed_status": seed_status, "seed_results": rows,
              "summary_statistics": summary, "paired_seed_differences": paired,
              "paired_vs_centralized": vs_central, "local_federated_seed_stability": local,
              "rank_stability": ranks, "variability_vs_effect": variability}
    if any(p is not None for p in (frozen_b1, frozen_b2, frozen_b3)):
        result["frozen_equivalence"] = _equivalence(seeds_dir / "seed_20260819",
                                                     Path(frozen_b1) if frozen_b1 else None,
                                                     Path(frozen_b2) if frozen_b2 else None,
                                                     Path(frozen_b3) if frozen_b3 else None)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "seed_status.json", {"definitions": definitions, **seed_status})
    _write_csv(out / "seed_results.csv", rows, RESULT_COLUMNS); _write_json(out / "seed_results.json", rows)
    _write_csv(out / "summary_statistics.csv", summary)
    paired_csv = paired["seed_differences"] + paired["summary"]
    _write_csv(out / "paired_seed_differences.csv", paired_csv); _write_json(out / "paired_seed_differences.json", paired)
    central_csv = [row for block in vs_central for row in block["seed_differences"] + block["summary"]]
    _write_csv(out / "paired_vs_centralized.csv", central_csv)
    _write_csv(out / "local_federated_seed_stability.csv", local)
    _write_csv(out / "rank_stability.csv", ranks)
    _write_csv(out / "variability_vs_effect.csv", variability)
    if "frozen_equivalence" in result:
        _write_json(out / "frozen_equivalence.json", result["frozen_equivalence"])
    if sensitivity_report is not None:
        shutil.copyfile(Path(sensitivity_report), out / "seed_sensitivity_report.json")
    (out / "b35_tables.md").write_text(_markdown(summary, rows, paired, local), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", help="Comma-separated seed list (default: all seed_* directories)")
    parser.add_argument("--sensitivity-report", type=Path)
    parser.add_argument("--frozen-b1", type=Path)
    parser.add_argument("--frozen-b2", type=Path)
    parser.add_argument("--frozen-b3", type=Path)
    args = parser.parse_args(argv)
    seeds = None if args.seeds is None else [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    aggregate(args.seeds_dir, args.out, seeds, args.sensitivity_report,
              args.frozen_b1, args.frozen_b2, args.frozen_b3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
