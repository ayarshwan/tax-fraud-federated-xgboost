from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import direct_b2
import taxsyn_fl.pipeline as pipeline
from b3_config import B3Config
from compare_b3 import ALL_MODEL_COLUMNS, STATES, _gap_row, compare, write_outputs
from compare_repro_b3 import compare_runs
from direct_b2 import run_direct_b2
from direct_config import DirectConfig
from local_central_b3 import run_b3
from synth_release import YEARS, make_release
from taxsyn_fl.config import ReleaseExpect, RunConfig
from taxsyn_fl.fed_runtime import JobInfo
from taxsyn_fl.manifest import sha256_file


def _pooled_trainer(calls: list):
    """Test double: deterministic pooled XGBoost standing in for a federated job."""
    def fake(client_arrays, params, rounds, out_model, tls=None, timeout=300, log_dir=None):
        features = np.vstack([part[0] for part in client_arrays])
        labels = np.concatenate([part[1] for part in client_arrays])
        weights = None if client_arrays[0][2] is None else np.concatenate(
            [part[2] for part in client_arrays])
        booster = xgb.train({**params, "nthread": 1},
                            xgb.DMatrix(features, label=labels, weight=weights),
                            num_boost_round=rounds)
        Path(out_model).parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(out_model))
        calls.append(len(labels))
        return booster, JobInfo(job_id="test-double", port=0, world=len(client_arrays),
                                started_utc="-", status="ok")
    return fake


def _tree_hash(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)).replace("\\", "/"):
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture(scope="module")
def comparison_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b3_compare")
    tables = make_release(root / "release")
    release = ReleaseExpect(release_id="release_synthetic_test", tax_units=1500,
                            rows=1500 * len(YEARS), states=list(STATES), years=YEARS)
    b1, b2, b3 = root / "b1", root / "b2", root / "b3"
    monkey = pytest.MonkeyPatch()
    monkey.setattr(pipeline, "train_federated_job", _pooled_trainer([]))
    monkey.setattr(direct_b2, "train_federated_job", _pooled_trainer([]))
    try:
        pipeline.run_cf_fsd_config(RunConfig(run_name="b1", tables=str(tables), folds=2,
            teacher_rounds=2, student_rounds=2, seed=20260819, release=release), b1)
        run_direct_b2(DirectConfig(run_name="b2", tables=str(tables), rounds=2,
                                   seed=20260819, release=release), b2)
        run_b3(B3Config(run_name="b3", tables=str(tables), rounds=2,
                        seed=20260819, release=release), b3)
    finally:
        monkey.undo()
    return root, b1, b2, b3


def test_comparison_tables_metrics_and_read_only(comparison_runs):
    root, b1, b2, b3 = comparison_runs
    before = {str(run): _tree_hash(run) for run in (b1, b2, b3)}
    result = compare(b1, b2, b3, reps=8, seed=7)
    assert result["comparable"] is True
    assert all(item["passed"] for item in result["preconditions"])
    assert all(item["passed"] and item["max_abs_discrepancy"] <= 1e-9
               for item in result["recompute_check"].values())
    assert [row["model"] for row in result["all_models"]] == [
        *(f"L_XGB_{state}" for state in STATES), "L_XGB (5 own-state models)",
        "G_XGB_DIRECT", "G_XGB_CF_FSD", "C_XGB"]
    assert set(result["all_models"][0]) == set(ALL_MODEL_COLUMNS)
    assert {row["state"] for row in result["per_state"]} == set(STATES)
    assert len(result["cross_state_matrix"]) == 2 * (len(STATES) + 3)
    assert {row["metric"] for row in result["gap_analysis"]} == {
        "auprc", "auroc", "capture_5pct", "mean_state_auprc", "worst_state_auprc"}
    assert len(result["criterion_winners"]) == 11
    for row in result["per_state"]:
        assert row["delta_direct_minus_local_auprc"] == pytest.approx(
            row["direct_auprc"] - row["local_auprc"])
        assert "bootstrap_direct_minus_local_ci_excludes_zero" in row
    for state in STATES:
        diagonal = next(row for row in result["cross_state_matrix"]
                        if row["metric"] == "auprc" and row["train_state"] == state)[state]
        local = next(row for row in result["per_state"] if row["state"] == state)["local_auprc"]
        assert diagonal == pytest.approx(local, abs=0)
    output = write_outputs(result, root / "output")
    assert all(path.exists() for path in output.values())
    assert list(pd.read_csv(output["all_models"]).columns) == list(ALL_MODEL_COLUMNS)
    assert {str(run): _tree_hash(run) for run in (b1, b2, b3)} == before


def test_gap_closure_formula_and_output_guard(comparison_runs):
    _root, b1, b2, b3 = comparison_runs
    result = compare(b1, b2, b3, reps=2)
    row = next(item for item in result["gap_analysis"] if item["metric"] == "auprc")
    if row["fraction_note"] is None:
        assert row["fraction_of_direct_gap_closed_by_cf"] == pytest.approx(
            row["cf_minus_direct"] / row["gap_central_minus_direct"])
    for run in (b1, b2, b3):
        with pytest.raises(ValueError, match="refusing"):
            write_outputs(result, run / "comparison")


def test_gap_closure_hand_checked_example():
    row = _gap_row("mean_state_auprc", direct=.4, cf=.5, central=.6, local_mean=.2)
    assert row["fraction_of_direct_gap_closed_by_cf"] == pytest.approx(.5)
    assert row["closure_vs_local_mean_direct"] == pytest.approx(.5)
    assert row["closure_vs_local_mean_cf"] == pytest.approx(.75)
    undefined = _gap_row("auprc", direct=.6, cf=.5, central=.4)
    assert undefined["fraction_of_direct_gap_closed_by_cf"] is None
    assert undefined["fraction_note"]


def test_shuffled_b2_keys_are_not_comparable(comparison_runs, tmp_path):
    _root, b1, b2, b3 = comparison_runs
    changed = tmp_path / "shuffled"
    shutil.copytree(b2, changed)
    path = changed / "test_predictions.parquet"
    pd.read_parquet(path).iloc[::-1].reset_index(drop=True).to_parquet(path, index=False)
    result = compare(b1, changed, b3, reps=2)
    assert result["comparable"] is False
    assert next(item for item in result["preconditions"] if item["name"] == "test_key_order")["passed"] is False


def _perturb_float(value) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "base_score":
                if isinstance(child, str) and child.startswith("["):
                    number = float(json.loads(child)[0])
                    value[key] = json.dumps([number * (1 + 1e-9)])
                else:
                    number = float(child)
                    value[key] = number * (1 + 1e-9)
                return True
            if _perturb_float(child):
                return True
    elif isinstance(value, list):
        return any(_perturb_float(child) for child in value)
    return False


def test_repro_verdicts(comparison_runs, tmp_path):
    _root, _b1, _b2, b3 = comparison_runs
    identical = tmp_path / "identical"
    shutil.copytree(b3, identical)
    assert compare_runs(b3, identical)["verdict"] == "EXACT_MATCH"

    summary = identical / "training_summary.json"
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["models"]["CA"]["train_seconds"] += 999
    summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    assert compare_runs(b3, identical)["verdict"] == "EXACT_MATCH"

    tiny = tmp_path / "tiny"
    shutil.copytree(b3, tiny)
    model_path = tiny / "models" / "centralized.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    assert _perturb_float(model)
    model_path.write_text(json.dumps(model), encoding="utf-8")
    manifest_path = tiny / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["models/centralized.json"] = {
        "sha256": sha256_file(model_path), "bytes": model_path.stat().st_size}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assert compare_runs(b3, tiny)["verdict"] == "NUMERICALLY_EQUIVALENT"

    changed = tmp_path / "score_changed"
    shutil.copytree(b3, changed)
    scores = changed / "local_scores_test.parquet"
    frame = pd.read_parquet(scores)
    frame.loc[0, "score_CA"] += 1e-3
    frame.to_parquet(scores, index=False)
    assert compare_runs(b3, changed)["verdict"] == "NON-REPRODUCIBLE"
