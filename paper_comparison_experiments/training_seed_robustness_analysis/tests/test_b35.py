from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import direct_b2
import taxsyn_fl.pipeline as pipeline
from b35_config import load_b35_config
from b3_config import B3Config
from direct_config import DirectConfig
from fixed_folds import fixed_fold_seed
from local_central_b3 import run_b3
from run_seed import run_seed
from seed_sensitivity import inspect_static, probe
from synth_release import STATES, YEARS, make_release, pooled_trainer
from taxsyn_fl.config import ReleaseExpect, RunConfig
from taxsyn_fl.fed_runtime import ProcRecord
from taxsyn_fl.pipeline import DEFAULT_PARAMS, STUDENT_PARAMS


def _release(n_units: int = 1500) -> ReleaseExpect:
    return ReleaseExpect(
        release_id="release_synthetic_test", tax_units=n_units,
        rows=n_units * len(YEARS), states=STATES, years=YEARS,
    )


def _write_config(path: Path, **updates) -> Path:
    raw = {
        "seeds": [20260819, 20260820],
        "fold_seed": 20260819,
        "methods": ["direct"],
        "configs": {"direct": "phase_b2_direct_fedxgb/configs/b2_direct_state5_standard.yaml"},
    }
    raw.update(updates)
    import yaml
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _recording_pooled_trainer(calls: list):
    base = pooled_trainer(calls)

    def fake(*args, **kwargs):
        model, job = base(*args, **kwargs)
        job.procs = [
            ProcRecord(role="server", pid=100, exit_code=0, killed=False),
            *[
                ProcRecord(role=f"worker{i}", pid=101 + i, exit_code=0, killed=False)
                for i in range(5)
            ],
        ]
        return model, job

    return fake


def _contract_from_data_contract(data_contract: dict, *, by_client: bool = False) -> dict:
    contract = {
        "rows": data_contract["rows"],
        "feature_count": data_contract["feature_count"],
        "feature_names_sha256": data_contract["feature_names_sha256"],
        "train_keys_sha256": data_contract["train_keys_sha256"],
        "test_keys_sha256": data_contract["test_keys_sha256"],
        "audited_rows": data_contract["operational_audits_train"],
        "audited_positives": data_contract["operational_audit_positives_train"],
        "clients": data_contract["clients"],
    }
    if by_client:
        contract["audited_by_client"] = {
            state: {
                "rows": data_contract["operational_audit_by_client"][state]["rows"],
                "positives": data_contract["operational_audit_by_client"][state]["positives"],
            }
            for state in STATES
        }
    return contract


def test_config_loader_rules(tmp_path):
    loaded = load_b35_config(_write_config(tmp_path / "ok.yaml"))
    assert loaded.seeds == [20260819, 20260820]
    assert loaded.configs["direct"].is_absolute()
    for updates, match in (
        ({"seeds": []}, "non-empty"),
        ({"seeds": [20260819, 20260819]}, "unique"),
        ({"seeds": [20260820]}, "original seed"),
        ({"seeds": [20260819, "20260820"]}, "integer"),
        ({"fold_seed": 7}, "fold_seed"),
        ({"surprise": True}, "unknown"),
    ):
        with pytest.raises(ValueError, match=match):
            load_b35_config(_write_config(tmp_path / f"bad_{len(list(tmp_path.iterdir()))}.yaml", **updates))


def test_fixed_fold_seed_is_stable_and_restored_on_normal_and_exception():
    frame = pd.DataFrame(
        {"client": ["A"] * 12 + ["B"] * 12, "target": [1, 0] * 12}
    )
    original = pipeline.balanced_audit_folds
    with fixed_fold_seed(20260819):
        a = pipeline.balanced_audit_folds(frame, "client", "target", n_folds=3, seed=1)
        b = pipeline.balanced_audit_folds(frame, "client", "target", n_folds=3, seed=2)
        assert np.array_equal(a, b)
    assert pipeline.balanced_audit_folds is original
    with pytest.raises(RuntimeError):
        with fixed_fold_seed(20260819):
            raise RuntimeError("boom")
    assert pipeline.balanced_audit_folds is original


def test_static_inspection_identifies_sampling():
    actual = inspect_static(
        {
            "direct": dict(DEFAULT_PARAMS),
            "cf_fsd_teacher": dict(DEFAULT_PARAMS),
            "cf_fsd_student": dict(STUDENT_PARAMS),
            "local": dict(DEFAULT_PARAMS),
            "centralized": dict(DEFAULT_PARAMS),
        }
    )
    assert all(record["seed_changes_training"] for record in actual.values())
    assert {"subsample", "colsample_bytree"} <= set(actual["direct"]["stochastic_mechanisms"])
    control = inspect_static(
        {"direct": {**DEFAULT_PARAMS, "subsample": 1.0, "colsample_bytree": 1.0}}
    )
    assert not control["direct"]["seed_changes_training"]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    n_units = 1500
    tables = make_release(tmp_path_factory.mktemp("release"), n_units=n_units)
    release = _release(n_units)
    b1 = RunConfig(
        run_name="b35_test", tables=str(tables), folds=2, teacher_rounds=3,
        student_rounds=3, release=release, xgb_params={"nthread": 1},
    )
    b2 = DirectConfig(
        run_name="b35_test", tables=str(tables), rounds=3, release=release,
        xgb_params={"nthread": 1},
    )
    b3 = B3Config(
        run_name="b35_test", tables=str(tables), rounds=3, release=release,
        xgb_params={"nthread": 1},
    )
    direct_discovery = tmp_path_factory.mktemp("b35_direct_contract")
    original = direct_b2.train_federated_job
    try:
        direct_b2.train_federated_job = _recording_pooled_trainer([])
        direct_b2.run_direct_b2(b2, direct_discovery)
    finally:
        direct_b2.train_federated_job = original
    direct_data_contract = json.loads(
        (direct_discovery / "data_contract.json").read_text(encoding="utf-8")
    )
    b2 = replace(b2, contract=_contract_from_data_contract(direct_data_contract))

    b3_discovery = tmp_path_factory.mktemp("b35_b3_contract")
    run_b3(b3, b3_discovery)
    b3_data_contract = json.loads(
        (b3_discovery / "data_contract.json").read_text(encoding="utf-8")
    )
    b3 = replace(
        b3, contract=_contract_from_data_contract(b3_data_contract, by_client=True)
    )
    return tables, b1, b2, b3


def test_run_seed_two_seeds_validates_and_keeps_folds_fixed(synthetic, tmp_path, monkeypatch):
    tables, b1, b2, b3 = synthetic
    calls = []
    fake = _recording_pooled_trainer(calls)
    monkeypatch.setattr(pipeline, "train_federated_job", fake)
    monkeypatch.setattr(direct_b2, "train_federated_job", fake)
    results = []
    for seed in (20260819, 20260820):
        out = tmp_path / f"seed_{seed}"
        result = run_seed(
            seed, out, tables=tables, b1_cfg=b1, b2_cfg=b2, b3_cfg=b3
        )
        results.append((out, result))
        assert result["status"] == "PASS"
        assert all((out / name).is_dir() for name in ("direct", "cf_fsd", "b3"))
        assert all(item["status"] == "PASS" for item in result["methods"].values())
    first = pd.read_parquet(results[0][0] / "cf_fsd" / "pseudo_targets.parquet")
    second = pd.read_parquet(results[1][0] / "cf_fsd" / "pseudo_targets.parquet")
    assert first["audit_fold"].equals(second["audit_fold"])
    for method in ("direct", "local_central"):
        assert results[0][1]["methods"][method]["model_sha256"] != results[1][1]["methods"][method]["model_sha256"]
    record = json.loads((results[0][0] / "seed_record.json").read_text(encoding="utf-8"))
    assert {
        "seed", "fold_seed", "started_utc", "finished_utc", "status",
        "methods", "environment", "code_ids",
    } <= set(record)


def test_probe_actual_and_control(synthetic, tmp_path):
    tables, _, _, b3 = synthetic
    report = probe(tables, tmp_path / "probe", config=b3)
    assert report["empirical"]["actual"]["any_model_hash_differs"]
    assert not report["empirical"]["control"]["any_model_hash_differs"]
    assert report["empirical"]["control"]["maximum_prediction_difference"] == 0
    assert report["conclusion"]["seed_changes_training_actual"]
    assert not report["conclusion"]["seed_changes_training_control"]


@pytest.mark.parametrize(
    "path", ["b1_frozen/new", "b2_frozen/new", "kaggle_out/x", "phase_b2_outputs/x", "phase_b3_outputs/x"]
)
def test_output_guard_refuses_frozen_looking_paths(tmp_path, path):
    with pytest.raises(ValueError, match="refusing"):
        run_seed(20260819, tmp_path / path, methods=["direct"], validate=False)
