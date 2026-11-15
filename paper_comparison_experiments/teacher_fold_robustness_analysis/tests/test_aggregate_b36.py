from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from aggregate_b36 import (
    BASE_METRICS,
    DEFAULT_FOLD_SEEDS,
    HEADLINE_METRICS,
    RESULT_METRICS,
    STATES,
    _original_positions,
    aggregate,
    main,
)


def _dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _metrics(value: float) -> dict:
    by_client = {
        state: {"auprc": value + index / 100, "rows": 10 + index, "positives": index + 1}
        for index, state in enumerate(STATES)
    }
    state_values = [item["auprc"] for item in by_client.values()]
    return {
        "test_latent": {"auprc": value, "auroc": value + 0.1, "brier": value / 10},
        "test_topk": {
            "1pct": {"precision": value + 0.01, "recall": value + 0.02, "f1": value + 0.03},
            "5pct": {"precision": value + 0.04, "recall": value + 0.05, "f1": value + 0.06},
        },
        "capture": {"1pct": value + 0.07, "5pct": value + 0.08},
        "test_clients": {
            "by_client": by_client,
            "auprc": {
                "mean": sum(state_values) / len(state_values),
                "worst": min(state_values),
                "std": 0.015,
                "range": max(state_values) - min(state_values),
            },
        },
    }


def _composition() -> list[dict]:
    rows = []
    for fold in range(5):
        row = {"fold": fold, "audited_rows": 20 + fold, "positives": fold + 1}
        for index, state in enumerate(STATES):
            row[state] = index + fold
            row[f"{state}_pos"] = int(index == fold)
        rows.append(row)
    return rows


def _run(root: Path, seed: int, value: float, *, with_validation: bool = True) -> Path:
    run = root / f"fold_seed_{seed}"
    _dump(run / "metrics.json", _metrics(value))
    _dump(run / "run_manifest.json", {"config": {"seed": 20260819}, "timings_seconds": {"total_s": value * 100}})
    _dump(run / "fold_record.json", {"fold_seed": seed, "training_seed": 20260819, "seconds": 999})
    _dump(run / "fold_assignment.json", {
        "fold_seed": seed, "training_seed": 20260819,
        "audit_fold_sha256": f"hash-{seed}", "fold_counts": {},
    })
    if with_validation:
        _dump(run / "fold_validation.json", {
            "passed": seed % 2 == 1, "composition": _composition(),
            "positives_min": 1, "positives_max": 5,
        })
    for index, name in enumerate(["student.json", *(f"teacher_fold{i}.json" for i in range(5))], 1):
        path = run / "models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * index)
    return run


def _b35(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "summary_statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "scope", "metric", "n", "mean", "std", "min", "max"])
        writer.writeheader()
        for metric in RESULT_METRICS:
            std = 0.05 if metric == "auprc" else 0.2 if metric == "auroc" else 0.01
            writer.writerow({"model": "G_XGB_CF_FSD", "scope": "pooled", "metric": metric,
                             "n": 5, "mean": 0.5, "std": std, "min": 0.4, "max": 0.6})
            writer.writerow({"model": "G_XGB_DIRECT", "scope": "pooled", "metric": metric,
                             "n": 5, "mean": 0.4, "std": 0.03, "min": 0.3, "max": 0.5})
    # Present because the real B3.5 directory contract includes this table.
    (root / "seed_results.csv").write_text("seed,model,scope\n", encoding="utf-8")
    return root


def _direct(root: Path, value: float = 0.15) -> Path:
    _dump(root / "metrics.json", _metrics(value))
    return root


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    folds = tmp_path / "folds"
    for seed, value in zip(DEFAULT_FOLD_SEEDS[:3], (0.1, 0.2, 0.3)):
        _run(folds, seed, value)
    return folds, _b35(tmp_path / "b35"), _direct(tmp_path / "direct"), tmp_path / "out"


def test_hand_computed_statistics_and_outputs(synthetic: tuple[Path, Path, Path, Path]) -> None:
    folds, b35, direct, out = synthetic
    report = aggregate(folds, b35, direct, out, fold_seeds=DEFAULT_FOLD_SEEDS[:3])
    auprc = next(row for row in report["fold_variability_summary"] if row["metric"] == "auprc")
    assert auprc["n"] == 3
    assert {key: auprc[key] for key in ("mean", "std", "min", "max", "range", "cv")} == pytest.approx(
        {"mean": 0.2, "std": 0.1, "min": 0.1, "max": 0.3, "range": 0.2, "cv": 0.5}
    )
    first = report["fold_seed_results"][0]
    assert first["model_bytes"] == 21
    assert first["runtime_s"] == pytest.approx(10)
    assert first["audit_fold_sha256"] == f"hash-{DEFAULT_FOLD_SEEDS[0]}"
    assert len(report["fold_composition"]) == 18  # five folds plus one summary per seed
    expected = {
        "fold_seed_results.csv", "fold_seed_results.json", "fold_composition.csv",
        "fold_variability_summary.csv", "training_vs_fold_variability.csv",
        "cf_vs_direct_by_fold.csv", "original_fold_position.csv", "b36_tables.md",
        "b36_summary.json",
    }
    assert {path.name for path in out.iterdir()} == expected


def test_larger_source_logic_both_ways(synthetic: tuple[Path, Path, Path, Path]) -> None:
    folds, b35, direct, out = synthetic
    report = aggregate(folds, b35, direct, out, fold_seeds=DEFAULT_FOLD_SEEDS[:3])
    rows = {row["metric"]: row for row in report["training_vs_fold_variability"]}
    assert rows["auprc"]["larger_source"] == "fold"
    assert rows["auroc"]["larger_source"] == "training"
    assert rows["auprc"]["ratio_fold_to_training"] == pytest.approx(2)


def _position_rows(metric: str, values: list[float]) -> list[dict]:
    rows = []
    for seed, value in zip(DEFAULT_FOLD_SEEDS, values):
        row = {name: 0.5 for name in RESULT_METRICS}
        row.update(fold_seed=seed, **{metric: value})
        rows.append(row)
    return rows


@pytest.mark.parametrize(
    ("values", "expected"),
    [([0.9, 0.8, 0.7, 0.6, 0.5], "favorable"),
     ([0.7, 0.8, 0.9, 0.6, 0.5], "typical"),
     ([0.5, 0.9, 0.8, 0.7, 0.6], "unfavorable")],
)
def test_original_position_labels(values: list[float], expected: str) -> None:
    positions, _ = _original_positions(_position_rows("auprc", values), DEFAULT_FOLD_SEEDS[0])
    assert next(row for row in positions if row["metric"] == "auprc")["label"] == expected


def test_brier_ranking_is_lower_better() -> None:
    positions, _ = _original_positions(_position_rows("brier", [0.1, 0.2, 0.3, 0.4, 0.5]), DEFAULT_FOLD_SEEDS[0])
    brier = next(row for row in positions if row["metric"] == "brier")
    assert brier["rank"] == 1
    assert brier["label"] == "favorable"
    assert brier["direction"] == "lower is better"


def test_overall_original_position_rule() -> None:
    rows = []
    for index, seed in enumerate(DEFAULT_FOLD_SEEDS):
        row = {metric: float(5 - index) for metric in RESULT_METRICS}
        rows.append({"fold_seed": seed, **row})
    positions, label = _original_positions(rows, DEFAULT_FOLD_SEEDS[0])
    assert label == "favorable"
    assert all(next(row for row in positions if row["metric"] == metric)["label"] == "favorable"
               for metric in HEADLINE_METRICS)


def test_missing_declared_seed_is_reported_and_n_adjusted(synthetic: tuple[Path, Path, Path, Path]) -> None:
    folds, b35, direct, out = synthetic
    declared = [*DEFAULT_FOLD_SEEDS[:3], DEFAULT_FOLD_SEEDS[4]]
    report = aggregate(folds, b35, direct, out, fold_seeds=declared)
    assert report["missing_fold_seeds"] == [DEFAULT_FOLD_SEEDS[4]]
    assert report["available_fold_seeds"] == list(DEFAULT_FOLD_SEEDS[:3])
    assert next(row for row in report["fold_variability_summary"] if row["metric"] == "auprc")["n"] == 3
    assert next(row for row in report["training_vs_fold_variability"] if row["metric"] == "auprc")["fold_n"] == 3


def test_cli(synthetic: tuple[Path, Path, Path, Path], tmp_path: Path) -> None:
    folds, b35, direct, _ = synthetic
    out = tmp_path / "cli-out"
    seeds = ",".join(map(str, DEFAULT_FOLD_SEEDS[:3]))
    assert main(["--folds-dir", str(folds), "--b35-dir", str(b35),
                 "--direct-reference", str(direct), "--fold-seeds", seeds,
                 "--original-fold-seed", str(DEFAULT_FOLD_SEEDS[0]), "--out", str(out)]) == 0
    summary = json.loads((out / "b36_summary.json").read_text(encoding="utf-8"))
    assert summary["declared_fold_seeds"] == list(DEFAULT_FOLD_SEEDS[:3])
    assert summary["direct_reference_path"] == str(direct.resolve())
