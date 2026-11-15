from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import direct_b2
import taxsyn_fl.pipeline as pipeline
from compare_direct_vs_cf_fsd import _metric_row, compare, write_outputs
from compare_repro import compare_runs
from direct_b2 import run_direct_b2
from direct_config import DirectConfig
from synth_release import STATES, YEARS, make_release, pooled_trainer
from taxsyn_fl.config import ReleaseExpect, RunConfig
from taxsyn_fl.manifest import sha256_file


def _tree_hash(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def _federated_environment() -> dict:
    return {
        "python": "test", "platform": "test", "numpy": "test", "pandas": "test",
        "xgboost": "test", "xgboost_USE_FEDERATED": True,
        "xgboost_USE_OPENMP": True, "git_commit": None, "git_dirty": False,
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("comparison")
    tables = make_release(root / "release")
    release = ReleaseExpect(
        release_id="release_synthetic_test", tax_units=1500, rows=1500 * 7,
        states=STATES, years=YEARS,
    )
    b1_cfg = RunConfig(
        run_name="comparison", tables=str(tables), folds=2, teacher_rounds=2,
        student_rounds=2, seed=20260819, release=release,
    )
    b2_cfg = DirectConfig(
        run_name="comparison", tables=str(tables), rounds=2, seed=20260819,
        release=release,
    )
    b1, direct_a, direct_b = root / "b1", root / "direct_a", root / "direct_b"
    monkey = pytest.MonkeyPatch()
    monkey.setattr(pipeline, "train_federated_job", pooled_trainer([]))
    monkey.setattr(direct_b2, "train_federated_job", pooled_trainer([]))
    monkey.setattr(pipeline, "environment_record", _federated_environment)
    monkey.setattr(direct_b2, "environment_record", _federated_environment)
    try:
        pipeline.run_cf_fsd_config(b1_cfg, b1)
        run_direct_b2(b2_cfg, direct_a)
        run_direct_b2(b2_cfg, direct_b)
    finally:
        monkey.undo()
    return root, b1, direct_a, direct_b


def test_comparison_end_to_end_and_inputs_are_read_only(runs):
    root, b1, direct, _direct_b = runs
    before = _tree_hash(b1)
    result = compare(b1, direct, reps=12, seed=7)
    assert result["comparable"] is True
    assert all(item["passed"] for item in result["preconditions"])
    skipped = {item["name"]: item["detail"] for item in result["preconditions"]}
    assert skipped["feature_names_sha256"] == "not recorded in B1"
    assert skipped["train_keys_sha256"] == "not recorded in B1"
    assert skipped["test_keys_sha256"] == "not recorded in B1"
    assert all(check["passed"] and check["max_abs_discrepancy"] <= 1e-9
               for check in result["recompute_check"].values())
    for row in result["rows"]:
        if isinstance(row["direct"], (int, float)) and isinstance(row["cf_fsd"], (int, float)):
            assert row["abs_diff"] == pytest.approx(row["cf_fsd"] - row["direct"])
            if row["direct"] == 0:
                assert row["rel_diff_pct"] is None
    zero = _metric_row("test", "zero", 0.0, 1.0, True)
    assert zero["rel_diff_pct"] is None
    for interval in result["paired_bootstrap_auprc_difference_cf_fsd_minus_direct"].values():
        assert {"mean", "lo", "hi", "reps", "ci_excludes_zero"} <= set(interval)
        assert interval["lo"] <= interval["mean"] <= interval["hi"]
    output = root / "comparison_output"
    json_path, csv_path = write_outputs(result, output)
    assert json_path.exists() and csv_path.exists()
    assert list(pd.read_csv(csv_path).columns) == [
        "group", "metric", "direct", "cf_fsd", "abs_diff", "rel_diff_pct",
        "higher_is_better", "cf_fsd_better",
    ]
    assert _tree_hash(b1) == before


def test_output_inside_either_run_is_refused(runs):
    _root, b1, direct, _direct_b = runs
    result = compare(b1, direct, reps=2)
    with pytest.raises(ValueError, match="refusing to write"):
        write_outputs(result, b1 / "comparison")
    with pytest.raises(ValueError, match="refusing to write"):
        write_outputs(result, direct / "comparison")


def test_changed_test_key_order_is_not_comparable(runs, tmp_path):
    _root, b1, direct, _direct_b = runs
    changed = tmp_path / "changed_order"
    shutil.copytree(direct, changed)
    predictions = pd.read_parquet(changed / "test_predictions.parquet")
    predictions.iloc[::-1].reset_index(drop=True).to_parquet(
        changed / "test_predictions.parquet", index=False
    )
    result = compare(b1, changed, reps=2)
    assert result["comparable"] is False
    assert next(item for item in result["preconditions"] if item["name"] == "test_key_order")[
        "passed"
    ] is False


def test_repro_identical_runs_except_informational_timing(runs):
    _root, _b1, direct_a, direct_b = runs
    result = compare_runs(direct_a, direct_b)
    assert result["verdict"] == "EXACT_MATCH"
    assert result["max_abs_prediction_diff"] == 0


def _perturb_base_score(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "base_score":
                if isinstance(child, (int, float)):
                    value[key] = child + 1e-9
                elif isinstance(child, str) and child.startswith("["):
                    parsed = json.loads(child)
                    value[key] = json.dumps([float(parsed[0]) + 1e-9])
                else:
                    value[key] = str(float(child) + 1e-9)
                return True
            if _perturb_base_score(child):
                return True
    elif isinstance(value, list):
        return any(_perturb_base_score(child) for child in value)
    return False


def test_repro_tiny_model_leaf_change_is_float_only(runs, tmp_path):
    _root, _b1, direct, _direct_b = runs
    changed = tmp_path / "float_only"
    shutil.copytree(direct, changed)
    model_path = changed / "models" / "direct.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    assert _perturb_base_score(model)
    model_path.write_text(json.dumps(model), encoding="utf-8")
    manifest_path = changed / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["models/direct.json"] = {
        "sha256": sha256_file(model_path), "bytes": model_path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result = compare_runs(direct, changed)
    assert result["verdict"] == "FLOAT_ONLY_DIFFERENCES"
    assert result["models"]["models/direct.json"]["float_only"] is True
    assert result["models"]["models/direct.json"]["differing_scalar_leaves"]


def test_repro_changed_prediction_score_is_different(runs, tmp_path):
    _root, _b1, direct, _direct_b = runs
    changed = tmp_path / "prediction_change"
    shutil.copytree(direct, changed)
    path = changed / "test_predictions.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "score"] += 1e-4
    frame.to_parquet(path, index=False)
    result = compare_runs(direct, changed)
    assert result["verdict"] == "DIFFERENT"
    assert result["max_abs_prediction_diff"] > 0


def test_session_specific_job_fields_are_informational_only(tmp_path):
    """Real Kaggle sessions differ in job id, port, pids, log paths and durations, nothing else."""
    import json

    from compare_repro import _only_informational_time_diff

    def payload(n, rounds=160):
        return {"rounds": rounds, "job": {"job_id": f"id{n}", "port": 1000 + n, "seconds_total": 30.0 + n,
                "seconds_ready": 1.0 + n, "started_utc": f"t{n}",
                "processes": [{"role": "worker0", "pid": n, "log": f"/x/{n}.log", "exit_code": 0}]}}

    files = {}
    for name, data in (("a", payload(1)), ("b", payload(2)), ("c", payload(2, rounds=161))):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(data))
    assert _only_informational_time_diff(files["a"], files["b"]) is True
    assert _only_informational_time_diff(files["a"], files["c"]) is False  # a real difference still counts
