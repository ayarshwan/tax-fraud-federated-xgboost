from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aggregate_b35 import LOCAL_AGGREGATE, aggregate


STATES = ("CA", "FL", "IL", "NY", "TX")


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _metric(ap: float, brier: float, state_aps: dict[str, float]) -> dict:
    vals = list(state_aps.values())
    avg = sum(vals) / len(vals)
    variance = sum((v - avg) ** 2 for v in vals) / len(vals)
    return {
        "test_latent": {"auprc": ap, "auroc": ap + 0.1, "brier": brier},
        "test_topk": {
            "1pct": {"precision": ap + .01, "recall": ap + .02, "f1": ap + .03},
            "5pct": {"precision": ap + .04, "recall": ap + .05, "f1": ap + .06},
        },
        "capture": {"1pct": ap + .07, "5pct": ap + .08},
        "test_clients": {
            "by_client": {state: {"auprc": value} for state, value in state_aps.items()},
            "auprc": {"mean": avg, "worst": min(vals), "std": math.sqrt(variance),
                      "range": max(vals) - min(vals)},
        },
    }


def _make_seed(root: Path, seed: int, direct_ap: float, cf_ap: float, central_ap: float,
               *, direct_brier: float, cf_brier: float, ca_local: float = .50,
               validation: bool = True) -> None:
    base = root / f"seed_{seed}"
    shifts = {state: i / 100 for i, state in enumerate(STATES)}
    direct_states = {state: direct_ap + shift for state, shift in shifts.items()}
    cf_states = {state: cf_ap + shift for state, shift in shifts.items()}
    central_states = {state: central_ap + shift for state, shift in shifts.items()}
    _write(base / "direct/metrics.json", _metric(direct_ap, direct_brier, direct_states))
    _write(base / "cf_fsd/metrics.json", _metric(cf_ap, cf_brier, cf_states))
    own = {}
    local_aps = {state: (ca_local if state == "CA" else .40 + i / 100)
                 for i, state in enumerate(STATES)}
    for state, ap in local_aps.items():
        own[state] = {
            "rows": 10, "positives": 2, "auprc": ap, "auroc": ap + .1, "brier": .2,
            "top1pct": {"precision": .1, "recall": .2, "f1": .13},
            "top5pct": {"precision": .2, "recall": .3, "f1": .24},
            "capture_1pct": .11, "capture_5pct": .22,
        }
    lav = list(local_aps.values())
    lm = sum(lav) / 5
    b3 = {"local": {"own_state": own,
                    "aggregate_auprc": {"mean": lm, "worst": min(lav),
                                        "std": (sum((v-lm)**2 for v in lav)/5) ** .5,
                                        "range": max(lav)-min(lav)}},
          "centralized": _metric(central_ap, .15, central_states)}
    _write(base / "b3/metrics.json", b3)
    models = {state: {"train_seconds": i + 1, "model_bytes": 100 + i}
              for i, state in enumerate(STATES)}
    models["centralized"] = {"train_seconds": 9, "model_bytes": 999}
    _write(base / "b3/training_summary.json", {"models": models})
    for method, duration in (("direct", 11), ("cf_fsd", 22), ("b3", 33)):
        _write(base / method / "run_manifest.json", {"timings_seconds": {"total_s": duration}})
    for path, text in ((base / "direct/models/direct.json", "direct"),
                       (base / "cf_fsd/models/student.json", "student"),
                       (base / "b3/models/centralized.json", "central")):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text, encoding="utf-8")
    methods = {
        "direct": {"status": "ok" if validation else "failed", "validation_passed": validation,
                   "failed_checks": [] if validation else [{"name": "model_hash"}]},
        "cf_fsd": {"status": "ok", "validation_passed": True, "failed_checks": []},
        "local_central": {"status": "ok", "validation_passed": True, "failed_checks": []},
    }
    _write(base / "seed_record.json", {"seed": seed, "fold_seed": 20260819,
                                        "status": "ok" if validation else "failed", "methods": methods})


@pytest.fixture
def fake_runs(tmp_path: Path) -> Path:
    root = tmp_path / "seeds"
    # CF wins, loses, then ties. Direct values have sample std exactly 0.1.
    _make_seed(root, 1, .40, .50, .45, direct_brier=.20, cf_brier=.10, ca_local=.45)
    _make_seed(root, 2, .50, .40, .55, direct_brier=.20, cf_brier=.30, ca_local=.45,
               validation=False)
    _make_seed(root, 3, .60, .60, .50, direct_brier=.20, cf_brier=.20, ca_local=.55)
    return root


def test_statistics_pairing_direction_and_local_blanks(fake_runs: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = aggregate(fake_runs, out, [1, 2, 3])
    summary = {(r["model"], r["metric"]): r for r in result["summary_statistics"]}
    direct = summary["G_XGB_DIRECT", "auprc"]
    assert direct["n"] == 3
    assert direct["mean"] == pytest.approx(.5)
    assert direct["std"] == pytest.approx(.1)
    assert (direct["min"], direct["max"]) == pytest.approx((.4, .6))
    assert (LOCAL_AGGREGATE, "mean_state_auprc") in summary

    paired = {r["metric"]: r for r in result["paired_seed_differences"]["summary"]}
    assert paired["auprc"]["mean"] == pytest.approx(0)
    assert paired["auprc"]["std"] == pytest.approx(.1)
    assert (paired["auprc"]["n_cf_better"], paired["auprc"]["n_direct_better"],
            paired["auprc"]["n_ties"]) == (1, 1, 1)
    # Negative CF-Direct Brier is a CF win, positive is a Direct win.
    assert (paired["brier"]["n_cf_better"], paired["brier"]["n_direct_better"],
            paired["brier"]["n_ties"]) == (1, 1, 1)
    assert paired["auprc"]["sign_summary"] == "1/3 seeds positive"

    local_rows = [r for r in result["seed_results"] if r["model"].startswith("L_XGB_")]
    assert local_rows and all(r["scope"] == "own_state" for r in local_rows)
    assert all(r["mean_state_auprc"] is None and r["auprc_CA"] is None and
               r["pipeline_runtime_s"] is None for r in local_rows)
    with (out / "seed_results.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert all(r["mean_state_auprc"] == "" and r["auprc_CA"] == ""
               for r in csv_rows if r["model"].startswith("L_XGB_"))


def test_status_local_flip_ranking_reversal_and_outputs(fake_runs: Path, tmp_path: Path) -> None:
    report = tmp_path / "sensitivity.json"
    report.write_bytes(b'{"unchanged":  true}\n')
    result = aggregate(fake_runs, tmp_path / "out", [1, 2, 3, 4], sensitivity_report=report)
    assert not result["seed_status"]["all_seeds_ok"]
    assert result["seed_status"]["missing_seeds"] == [4]
    assert result["seed_status"]["failed_seeds"] == [2]
    seed2 = next(r for r in result["seed_status"]["seeds"] if r["seed"] == 2)
    assert seed2["methods"]["direct"]["failed_checks"] == ["model_hash"]
    ca = next(r for r in result["local_federated_seed_stability"] if r["state"] == "CA")
    assert ca["direct_wins"] == "2/3"
    assert ca["changes_across_seeds"] is True
    ap_ranks = [r for r in result["rank_stability"] if r["metric"] == "auprc"]
    assert ap_ranks and all(r["ranking_reverses"] for r in ap_ranks)
    assert (tmp_path / "out/seed_sensitivity_report.json").read_bytes() == report.read_bytes()
    for name in ("seed_status.json", "seed_results.json", "summary_statistics.csv",
                 "paired_seed_differences.csv", "paired_seed_differences.json",
                 "paired_vs_centralized.csv", "local_federated_seed_stability.csv",
                 "rank_stability.csv", "variability_vs_effect.csv", "b35_tables.md"):
        assert (tmp_path / "out" / name).exists()


def test_n1_std_null_and_output_refusal(tmp_path: Path) -> None:
    root = tmp_path / "seeds"
    _make_seed(root, 9, .4, .5, .45, direct_brier=.2, cf_brier=.1)
    result = aggregate(root, tmp_path / "out", [9])
    row = next(r for r in result["summary_statistics"]
               if r["model"] == "G_XGB_DIRECT" and r["metric"] == "auprc")
    assert row["std"] is None
    with pytest.raises(ValueError, match="OUT_DIR"):
        aggregate(root, root / "bad", [9])
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    with pytest.raises(ValueError, match="OUT_DIR"):
        aggregate(root, frozen / "bad", [9], frozen_b2=frozen)


def test_frozen_equivalence_byte_and_score_verdicts(tmp_path: Path) -> None:
    root = tmp_path / "seeds"
    _make_seed(root, 20260819, .4, .5, .45, direct_brier=.2, cf_brier=.1)
    current = root / "seed_20260819/direct"
    pd.DataFrame({"score": [.1, .2]}).to_parquet(current / "test_predictions.parquet", index=False)

    frozen_same = tmp_path / "frozen_same"
    (frozen_same / "models").mkdir(parents=True)
    (frozen_same / "models/direct.json").write_text("direct", encoding="utf-8")
    pd.DataFrame({"score": [.1, .2]}).to_parquet(frozen_same / "test_predictions.parquet", index=False)
    same = aggregate(root, tmp_path / "out_same", [20260819], frozen_b2=frozen_same)
    assert same["frozen_equivalence"]["models"][0]["verdict"] == "BYTE_IDENTICAL"

    frozen_scores = tmp_path / "frozen_scores"
    (frozen_scores / "models").mkdir(parents=True)
    (frozen_scores / "models/direct.json").write_text("different", encoding="utf-8")
    pd.DataFrame({"score": [.1, .2]}).to_parquet(frozen_scores / "test_predictions.parquet", index=False)
    scores = aggregate(root, tmp_path / "out_scores", [20260819], frozen_b2=frozen_scores)
    assert scores["frozen_equivalence"]["models"][0]["verdict"] == "SCORES_IDENTICAL"

    pd.DataFrame({"score": [.1, .3]}).to_parquet(frozen_scores / "test_predictions.parquet", index=False)
    different = aggregate(root, tmp_path / "out_different", [20260819], frozen_b2=frozen_scores)
    record = different["frozen_equivalence"]["models"][0]
    assert record["verdict"] == "DIFFERENT"
    assert record["max_abs_score_difference"] == pytest.approx(.1)
