"""Aggregate Phase B3.6 fold-assignment sensitivity results.

The input run directories are treated as immutable.  Across-run standard
deviations are sample standard deviations (ddof=1), matching Phase B3.5.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from aggregate_b35 import _clean, _fill_metrics, _stats, _write_csv, _write_json


STATES = ("CA", "FL", "IL", "NY", "TX")
DEFAULT_FOLD_SEEDS = (20260819, 20260820, 20260821, 20260822, 20260823)
BASE_METRICS = (
    "auprc", "auroc", "brier", "top1_precision", "top1_recall", "top1_f1",
    "top5_precision", "top5_recall", "top5_f1", "capture_1pct", "capture_5pct",
    "mean_state_auprc", "worst_state_auprc", "state_auprc_std", "state_auprc_range",
)
STATE_METRICS = tuple(f"auprc_{state}" for state in STATES)
OPERATIONAL_METRICS = ("runtime_s", "federated_jobs", "model_bytes")
RESULT_METRICS = BASE_METRICS + STATE_METRICS + OPERATIONAL_METRICS
RESULT_COLUMNS = (
    "fold_seed", "training_seed", *RESULT_METRICS,
    "audit_fold_sha256", "fold_validation_passed",
)
COMPOSITION_COLUMNS = (
    "fold_seed", "scope", "fold", "audited_rows", "positives",
    *STATES, *(f"{state}_pos" for state in STATES), "positives_min", "positives_max",
)
VARIABILITY_METRICS = RESULT_METRICS
COMPARISON_METRICS = (
    "auprc", "capture_1pct", "capture_5pct", "worst_state_auprc", "auroc", "brier",
)
TRAINING_VS_FOLD_METRICS = (
    "auprc", "auroc", "brier", "capture_1pct", "capture_5pct",
    "worst_state_auprc", "mean_state_auprc", "state_auprc_std",
)
HEADLINE_METRICS = ("auprc", "capture_5pct", "worst_state_auprc", "auroc")
LOWER_IS_BETTER = {"brier", "state_auprc_std", "state_auprc_range", "runtime_s", "federated_jobs", "model_bytes"}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _model_bytes(run: Path) -> int | None:
    """Return bytes for the student and every available teacher model."""
    models = run / "models"
    paths = [models / "student.json", *(models / f"teacher_fold{i}.json" for i in range(5))]
    sizes = [path.stat().st_size for path in paths if path.is_file()]
    return sum(sizes) if sizes else None


def _run_row(fold_seed: int, run: Path) -> dict[str, Any]:
    metrics = _json(run / "metrics.json")
    manifest_path = run / "run_manifest.json"
    manifest = _json(manifest_path) if manifest_path.exists() else {}
    assignment_path = run / "fold_assignment.json"
    assignment = _json(assignment_path) if assignment_path.exists() else {}
    record_path = run / "fold_record.json"
    record = _json(record_path) if record_path.exists() else {}
    validation_path = run / "fold_validation.json"
    validation = _json(validation_path) if validation_path.exists() else None
    row = {column: None for column in RESULT_COLUMNS}
    row["fold_seed"] = fold_seed
    row["training_seed"] = assignment.get(
        "training_seed", record.get("training_seed", manifest.get("config", {}).get("seed"))
    )
    _fill_metrics(row, metrics)
    row["runtime_s"] = manifest.get("timings_seconds", {}).get("total_s")
    if row["runtime_s"] is None:
        row["runtime_s"] = record.get("seconds")
    row["federated_jobs"] = 6
    row["model_bytes"] = _model_bytes(run)
    row["audit_fold_sha256"] = assignment.get("audit_fold_sha256")
    row["fold_validation_passed"] = None if validation is None else bool(validation.get("passed", False))
    return row


def _composition_from_assignment(assignment: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fold, item in sorted(assignment.get("fold_counts", {}).items(), key=lambda pair: int(pair[0])):
        row = {"fold": int(fold), "audited_rows": item.get("rows"), "positives": item.get("positives")}
        clients = item.get("clients", {})
        for state in STATES:
            row[state] = clients.get(state, {}).get("rows", 0)
            row[f"{state}_pos"] = clients.get(state, {}).get("positives", 0)
        rows.append(row)
    return rows


def _composition_rows(fold_seed: int, run: Path) -> list[dict[str, Any]]:
    validation_path = run / "fold_validation.json"
    validation = _json(validation_path) if validation_path.exists() else {}
    composition = validation.get("composition") or []
    if not composition:
        assignment_path = run / "fold_assignment.json"
        composition = _composition_from_assignment(_json(assignment_path)) if assignment_path.exists() else []
    rows = []
    for item in composition:
        row = {column: None for column in COMPOSITION_COLUMNS}
        row.update(item)
        row.update(fold_seed=fold_seed, scope="fold")
        rows.append(row)
    positives = [row["positives"] for row in rows if row.get("positives") is not None]
    summary = {column: None for column in COMPOSITION_COLUMNS}
    summary.update(
        fold_seed=fold_seed,
        scope="summary",
        positives_min=validation.get("positives_min", min(positives) if positives else None),
        positives_max=validation.get("positives_max", max(positives) if positives else None),
    )
    rows.append(summary)
    return rows


def _extended_stats(values: Iterable[Any]) -> dict[str, Any]:
    stats = _stats(values)
    minimum, maximum, average = stats["min"], stats["max"], stats["mean"]
    spread = None if minimum is None or maximum is None else maximum - minimum
    cv = None if average in (None, 0) or stats["std"] is None else stats["std"] / abs(average)
    return {key: stats[key] for key in ("n", "mean", "std", "min", "max")} | {
        "range": spread, "cv": cv,
    }


def _variability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"metric": metric, **_extended_stats(row.get(metric) for row in rows)}
            for metric in VARIABILITY_METRICS]


def _read_b35_summary(b35_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    path = b35_dir / "summary_statistics.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {(row["model"], row["metric"]): row for row in csv.DictReader(stream)}


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def _training_vs_fold(
    variability: list[dict[str, Any]], b35_dir: Path
) -> list[dict[str, Any]]:
    training = _read_b35_summary(b35_dir)
    fold = {row["metric"]: row for row in variability}
    out = []
    for metric in TRAINING_VS_FOLD_METRICS:
        train = training.get(("G_XGB_CF_FSD", metric), {})
        training_std, training_min, training_max = (
            _number(train.get("std")), _number(train.get("min")), _number(train.get("max"))
        )
        fold_std = fold[metric]["std"]
        training_range = None if training_min is None or training_max is None else training_max - training_min
        ratio = None if training_std in (None, 0) or fold_std is None else fold_std / training_std
        training_n = int(float(train["n"])) if train.get("n") not in (None, "") else 0
        fold_n = fold[metric]["n"]
        out.append({
            "metric": metric, "training_n": training_n, "fold_n": fold_n,
            "training_std": training_std, "fold_std": fold_std,
            "ratio_fold_to_training": ratio, "training_range": training_range,
            "fold_range": fold[metric]["range"],
            "larger_source": None if training_std is None or fold_std is None else
                ("fold" if fold_std > training_std else "training"),
            "note": f"training n={training_n}; fold n={fold_n}" +
                    (" (n=5 each)" if training_n == fold_n == 5 else ""),
        })
    return out


def _direct_metrics(reference: Path) -> dict[str, Any]:
    row: dict[str, Any] = {}
    _fill_metrics(row, _json(reference / "metrics.json"))
    return row


def _cf_vs_direct(rows: list[dict[str, Any]], reference: Path) -> list[dict[str, Any]]:
    direct = _direct_metrics(reference)
    seed_rows = []
    for source in rows:
        item: dict[str, Any] = {"row_type": "fold_seed", "fold_seed": source["fold_seed"]}
        for metric in COMPARISON_METRICS:
            left, right = source.get(metric), direct.get(metric)
            difference = None if left is None or right is None else left - right
            item[metric] = difference
            item[f"{metric}_cf_better"] = None if difference is None else (
                difference < 0 if metric == "brier" else difference > 0
            )
        seed_rows.append(item)
    summaries = []
    for metric in COMPARISON_METRICS:
        values = [item[metric] for item in seed_rows if item[metric] is not None]
        flags = [item[f"{metric}_cf_better"] for item in seed_rows
                 if item[f"{metric}_cf_better"] is not None]
        summaries.append({
            "row_type": "summary", "metric": metric,
            "mean_diff": _stats(values)["mean"], "min_diff": min(values) if values else None,
            "n_available": len(values), "count_cf_better": sum(flags),
        })
    return seed_rows + summaries


def _position_label(rank: int, n: int) -> str:
    if rank <= min(2, n):
        return "favorable"
    if rank > max(n - 2, 2):
        return "unfavorable"
    return "typical"


def _original_positions(
    rows: list[dict[str, Any]], original_fold_seed: int
) -> tuple[list[dict[str, Any]], str]:
    original = next((row for row in rows if row["fold_seed"] == original_fold_seed), None)
    out = []
    if original is not None:
        for metric in VARIABILITY_METRICS:
            available = [(row["fold_seed"], row.get(metric)) for row in rows if row.get(metric) is not None]
            value = original.get(metric)
            if value is None:
                continue
            reverse = metric not in LOWER_IS_BETTER
            ordered = sorted(available, key=lambda pair: (pair[1], pair[0]), reverse=reverse)
            # Competition ranking is deterministic and gives tied values the same rank.
            better = sum((candidate > value) if reverse else (candidate < value) for _, candidate in available)
            rank = better + 1
            n = len(available)
            median = pd.Series([candidate for _, candidate in available]).median()
            relation = "at median" if value == median else ("above median" if value > median else "below median")
            out.append({
                "metric": metric, "original_fold_seed": original_fold_seed, "value": value,
                "rank": rank, "n": n, "percentile_description": f"rank {rank} of {n} (1 = best)",
                "median_relation": relation, "label": _position_label(rank, n),
                "direction": "lower is better" if metric in LOWER_IS_BETTER else "higher is better",
            })
    labels = [row["label"] for row in out if row["metric"] in HEADLINE_METRICS]
    majority = len(HEADLINE_METRICS) // 2 + 1
    overall = next((label for label in ("typical", "favorable", "unfavorable")
                    if labels.count(label) >= majority), "INCONCLUSIVE")
    return out, overall


def _format(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def _md_table(rows: list[dict[str, Any]], columns: list[str]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_format(row.get(column)).replace("|", "\\|") for column in columns) + " |")
    return lines


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Phase B3.6 fold-assignment sensitivity", "",
        "Descriptive comparisons only; no statistical-significance claims are made. Sample standard deviations use ddof=1.", "",
        f"Declared fold seeds: {', '.join(map(str, result['declared_fold_seeds']))}.",
        f"Available: {len(result['fold_seed_results'])}; missing: {result['missing_fold_seeds'] or 'none'}.", "",
        "## Fold-seed results", "",
    ]
    lines += _md_table(result["fold_seed_results"], ["fold_seed", "auprc", "auroc", "brier", "capture_1pct", "capture_5pct", "worst_state_auprc", "fold_validation_passed"])
    lines += ["", "## Fold composition", ""]
    lines += _md_table(result["fold_composition"], list(COMPOSITION_COLUMNS))
    lines += ["", "## Fold variability", ""]
    lines += _md_table(result["fold_variability_summary"], ["metric", "n", "mean", "std", "min", "max", "range", "cv"])
    lines += ["", "## Training-seed versus fold-seed variability", ""]
    lines += _md_table(result["training_vs_fold_variability"], ["metric", "training_n", "fold_n", "training_std", "fold_std", "ratio_fold_to_training", "training_range", "fold_range", "larger_source", "note"])
    lines += ["", "## CF-FSD minus frozen Direct", ""]
    cf_seed = [row for row in result["cf_vs_direct_by_fold"] if row["row_type"] == "fold_seed"]
    lines += _md_table(cf_seed, ["fold_seed", *COMPARISON_METRICS, *(f"{m}_cf_better" for m in COMPARISON_METRICS)])
    lines += ["", "### Difference summary", ""]
    lines += _md_table([row for row in result["cf_vs_direct_by_fold"] if row["row_type"] == "summary"], ["metric", "mean_diff", "min_diff", "n_available", "count_cf_better"])
    lines += ["", "## Original-fold position", "",
              "Labels are direction-aware: ranks 1-2 are favorable, ranks 4-5 are unfavorable, and rank 3 is typical when n=5.",
              "Overall is representative/favorable/unfavorable only when that label has a majority across AUPRC, capture@5%, worst-state AUPRC, and AUROC; otherwise it is INCONCLUSIVE.", ""]
    lines += _md_table(result["original_fold_position"], ["metric", "value", "rank", "n", "percentile_description", "median_relation", "direction", "label"])
    lines += ["", f"Overall original-fold label: **{result['original_fold_label']}**.", ""]
    return "\n".join(lines)


def aggregate(
    folds_dir: str | Path,
    b35_dir: str | Path,
    direct_reference: str | Path,
    out_dir: str | Path,
    *,
    fold_seeds: Iterable[int] = DEFAULT_FOLD_SEEDS,
    original_fold_seed: int = 20260819,
) -> dict[str, Any]:
    """Write B3.6 aggregate artifacts and return the assembled report."""
    folds, b35, direct, out = map(Path, (folds_dir, b35_dir, direct_reference, out_dir))
    if _inside(out, folds) or _inside(out, b35) or _inside(out, direct):
        raise ValueError("--out must not be inside an input directory")
    declared = list(dict.fromkeys(int(seed) for seed in fold_seeds))
    rows: list[dict[str, Any]] = []
    composition: list[dict[str, Any]] = []
    missing = []
    for seed in declared:
        run = folds / f"fold_seed_{seed}"
        if not run.is_dir() or not (run / "metrics.json").is_file():
            missing.append(seed)
            continue
        rows.append(_run_row(seed, run))
        composition.extend(_composition_rows(seed, run))
    variability = _variability(rows)
    training_vs_fold = _training_vs_fold(variability, b35)
    comparison = _cf_vs_direct(rows, direct)
    positions, overall = _original_positions(rows, original_fold_seed)
    overall_public = "representative" if overall == "typical" else overall
    result = {
        "definitions": {
            "fold_std": "Sample standard deviation (ddof=1); null for n < 2.",
            "cv": "std / abs(mean); null when std is unavailable or mean is zero.",
            "difference": "CF-FSD minus frozen Direct; higher is better except for Brier score.",
            "original_label_rule": (
                "Per metric, best/second-best=favorable, worst/second-worst=unfavorable, otherwise typical, "
                "using lower-is-better where declared. Overall is representative if typical has a majority "
                "of headline metrics, favorable/unfavorable if that label has a majority, otherwise INCONCLUSIVE."
            ),
        },
        "declared_fold_seeds": declared,
        "available_fold_seeds": [row["fold_seed"] for row in rows],
        "missing_fold_seeds": missing,
        "training_seed": next((row["training_seed"] for row in rows if row["training_seed"] is not None), 20260819),
        "original_fold_seed": original_fold_seed,
        "direct_reference_path": str(direct.resolve()),
        "fold_seed_results": rows,
        "fold_composition": composition,
        "fold_variability_summary": variability,
        "training_vs_fold_variability": training_vs_fold,
        "cf_vs_direct_by_fold": comparison,
        "original_fold_position": positions,
        "original_fold_label": overall_public,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "fold_seed_results.csv", rows, RESULT_COLUMNS)
    _write_json(out / "fold_seed_results.json", rows)
    _write_csv(out / "fold_composition.csv", composition, COMPOSITION_COLUMNS)
    _write_csv(out / "fold_variability_summary.csv", variability)
    _write_csv(out / "training_vs_fold_variability.csv", training_vs_fold)
    _write_csv(out / "cf_vs_direct_by_fold.csv", comparison)
    _write_csv(out / "original_fold_position.csv", positions)
    _write_json(out / "b36_summary.json", result)
    (out / "b36_tables.md").write_text(_markdown(result), encoding="utf-8")
    return _clean(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds-dir", required=True, type=Path)
    parser.add_argument("--b35-dir", required=True, type=Path)
    parser.add_argument("--direct-reference", required=True, type=Path)
    parser.add_argument("--original-fold-seed", type=int, default=20260819)
    parser.add_argument("--fold-seeds", default=",".join(map(str, DEFAULT_FOLD_SEEDS)),
                        help="Comma-separated predeclared fold seeds")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    seeds = [int(value.strip()) for value in args.fold_seeds.split(",") if value.strip()]
    aggregate(args.folds_dir, args.b35_dir, args.direct_reference, args.out,
              fold_seeds=seeds, original_fold_seed=args.original_fold_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
