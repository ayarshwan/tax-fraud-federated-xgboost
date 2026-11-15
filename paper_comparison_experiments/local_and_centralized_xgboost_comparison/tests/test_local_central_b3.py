from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from b3_config import B3Config, load_b3_config
from contract_utils import feature_names_sha256, key_sha256
from local_central_b3 import ContractError, run_b3
from synth_release import STATES, YEARS, make_release
from taxsyn_fl.clients import assign_clients
from taxsyn_fl.config import ReleaseExpect
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.encoding import encode_frame, fit_category_maps
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS
from taxsyn_fl.history import add_causal_history
from taxsyn_fl.manifest import sha256_file
from taxsyn_fl.pipeline import DEFAULT_PARAMS, clipped_inverse_propensity


def _prepared(tables: Path):
    panel = load_panel(tables)
    panel, features = add_causal_history(panel, FULL54, MONETARY_FOR_DELTAS)
    masks = prospective_masks(panel)
    train = panel.loc[masks["train"]].copy()
    validation = panel.loc[masks["validation"]].copy()
    test = panel.loc[masks["test"]].copy()
    for frame in (train, validation, test):
        frame["client_id"] = assign_clients(frame, "state5")
    maps = fit_category_maps(train, features)
    x_train, _ = encode_frame(train, features, maps)
    x_test, _ = encode_frame(test, features, maps)
    return train, validation, test, features, x_train, x_test


def _contract(tables: Path) -> dict:
    train, validation, test, features, _x_train, _x_test = _prepared(tables)
    audited = operational_audit_mask(train).to_numpy()
    audited_frame = train.loc[audited]
    by_client = {}
    for state in sorted(audited_frame["client_id"].unique()):
        selected = audited_frame["client_id"] == state
        by_client[state] = {
            "rows": int(selected.sum()),
            "positives": int(audited_frame.loc[selected, "observed_positive_gap"].sum()),
        }
    return {
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "feature_count": len(features),
        "feature_names_sha256": feature_names_sha256(features),
        "train_keys_sha256": key_sha256(train),
        "test_keys_sha256": key_sha256(test),
        "audited_rows": int(audited.sum()),
        "audited_positives": int(train.loc[audited, "observed_positive_gap"].sum()),
        "audited_by_client": by_client,
        "clients": STATES,
    }


def _config(tables: Path, contract: dict | None = None, rounds: int = 2) -> B3Config:
    return B3Config(
        run_name="b3_synthetic",
        tables=str(tables),
        rounds=rounds,
        release=ReleaseExpect(
            release_id="release_synthetic_test",
            tax_units=1500,
            rows=1500 * 7,
            states=STATES,
            years=YEARS,
        ),
        contract={} if contract is None else contract,
    )


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    tables = make_release(tmp_path_factory.mktemp("b3release"))
    cfg = _config(tables, _contract(tables))
    out = tmp_path_factory.mktemp("local_central_out")
    metrics = run_b3(cfg, out)
    return tables, out, cfg, metrics


def test_end_to_end_artifacts_and_manifest(completed_run):
    _tables, out, _cfg, _metrics = completed_run
    expected = {
        *(f"models/local_{state}.json" for state in STATES),
        "models/centralized.json",
        "local_scores_test.parquet",
        "centralized_test_predictions.parquet",
        "training_rows.parquet",
        "training_summary.json",
        "metrics.json",
        "data_contract.json",
        "run_config.json",
        "run_manifest.json",
    }
    assert all((out / relative).exists() for relative in expected)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["method"] == "Local (x5) and Centralized XGBoost references (L_XGB_*, C_XGB)"
    for relative, record in manifest["artifacts"].items():
        assert sha256_file(out / relative) == record["sha256"]
    assert list(pd.read_parquet(out / "centralized_test_predictions.parquet").columns) == [
        "tax_unit_id", "tax_year", "state", "client_id", "latent_positive_gap",
        "true_tax_gap_amount", "panel_weight", "score",
    ]
    assert list(pd.read_parquet(out / "local_scores_test.parquet").columns) == [
        "tax_unit_id", "tax_year", "state", "client_id", "latent_positive_gap",
        "true_tax_gap_amount", "panel_weight", "score_CA", "score_FL", "score_IL",
        "score_NY", "score_TX",
    ]


def test_training_rows_local_and_central_weights(completed_run):
    tables, out, cfg, _metrics = completed_run
    train, _validation, _test, _features, _x_train, _x_test = _prepared(tables)
    audited_mask = operational_audit_mask(train).to_numpy()
    audited = train.loc[audited_mask].reset_index(drop=True)
    actual = pd.read_parquet(out / "training_rows.parquet")
    assert "latent_positive_gap" not in actual.columns
    assert actual[["tax_unit_id", "tax_year"]].equals(audited[["tax_unit_id", "tax_year"]])
    assert np.array_equal(actual["observed_label"], audited["observed_positive_gap"])
    assert np.array_equal(actual["state"], actual["client_id"])
    for state in STATES:
        selected = actual["state"] == state
        expected = clipped_inverse_propensity(
            actual.loc[selected, "propensity"].to_numpy(), cfg.ipw_clip_quantile
        )
        assert np.array_equal(actual.loc[selected, "weight_local"].to_numpy(), expected)
        source_keys = set(map(tuple, audited.loc[audited["state"] == state, ["tax_unit_id", "tax_year"]].to_numpy()))
        actual_keys = set(map(tuple, actual.loc[selected, ["tax_unit_id", "tax_year"]].to_numpy()))
        assert actual_keys == source_keys
    direct_weights = clipped_inverse_propensity(
        audited["operational_selection_probability"].to_numpy(float), cfg.ipw_clip_quantile
    )
    assert np.array_equal(actual["weight_central"].to_numpy(), direct_weights)


def test_params_and_models_equal_independent_plain_xgboost(completed_run):
    tables, out, cfg, _metrics = completed_run
    train, _validation, _test, _features, x_train, x_test = _prepared(tables)
    actual_rows = pd.read_parquet(out / "training_rows.parquet")
    predictions = pd.read_parquet(out / "local_scores_test.parquet")
    central_predictions = pd.read_parquet(out / "centralized_test_predictions.parquet")
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    expected_params = {
        **DEFAULT_PARAMS,
        **cfg.xgb_params,
        "seed": cfg.seed,
        "scale_pos_weight": cfg.pos_scale,
    }
    assert all(row["params"] == expected_params for row in summary["models"].values())
    audited_idx = np.flatnonzero(operational_audit_mask(train).to_numpy())
    labels = train["observed_positive_gap"].to_numpy(float)
    central = xgb.train(
        expected_params,
        xgb.DMatrix(
            x_train[audited_idx], label=labels[audited_idx],
            weight=actual_rows["weight_central"].to_numpy(),
        ),
        num_boost_round=cfg.rounds,
    )
    assert np.allclose(
        central.predict(xgb.DMatrix(x_test)), central_predictions["score"].to_numpy(),
        atol=0, rtol=0,
    )
    audited_clients = train.iloc[audited_idx]["client_id"].astype(str).to_numpy()
    for state in STATES:
        positions = np.flatnonzero(audited_clients == state)
        idx = audited_idx[positions]
        local = xgb.train(
            expected_params,
            xgb.DMatrix(
                x_train[idx], label=labels[idx],
                weight=actual_rows.loc[actual_rows["state"] == state, "weight_local"].to_numpy(),
            ),
            num_boost_round=cfg.rounds,
        )
        assert np.allclose(
            local.predict(xgb.DMatrix(x_test)), predictions[f"score_{state}"].to_numpy(),
            atol=0, rtol=0,
        )


def test_cross_state_diagonal_equals_own_state(completed_run):
    _tables, _out, _cfg, metrics = completed_run
    for state in STATES:
        assert metrics["local"]["cross_state_auprc"][state][state] == pytest.approx(
            metrics["local"]["own_state"][state]["auprc"], abs=0
        )


def test_contract_mismatch_writes_failed_contract(completed_run, tmp_path):
    tables, _out, _cfg, _metrics = completed_run
    destination = tmp_path / "mismatch"
    with pytest.raises(ContractError, match="feature_count"):
        run_b3(_config(tables, {"feature_count": -1}), destination)
    check = json.loads((destination / "data_contract.json").read_text(encoding="utf-8"))[
        "contract_check"
    ]
    assert check["passed"] is False
    assert any("feature_count" in item for item in check["mismatches"])
    assert not list((destination / "models").glob("*.json"))


def _copy_and_set_state_positives(source: Path, destination: Path, state: str, positives: int) -> Path:
    shutil.copytree(source.parent, destination / "shard=000")
    tables = destination / "shard=000" / "tables"
    flat = pd.read_parquet(tables / "flat_features.parquet")
    observed_path = tables / "labels_observed.parquet"
    observed = pd.read_parquet(observed_path)
    target = (
        flat["state"].eq(state)
        & flat["tax_year"].between(2019, 2022)
        & observed["audit_selected"].astype(bool)
        & ~observed["selection_channel"].str.lower().str.contains("research|random")
    )
    indices = np.flatnonzero(target.to_numpy())
    assert len(indices) >= positives
    observed.loc[indices, "observed_tax_gap_amount"] = 0.0
    observed.loc[indices[:positives], "observed_tax_gap_amount"] = 100.0
    observed.to_parquet(observed_path, index=False)
    return tables


def test_zero_positive_errors_and_low_positive_trains(completed_run, tmp_path):
    tables, _out, _cfg, _metrics = completed_run
    zero_tables = _copy_and_set_state_positives(tables, tmp_path / "zero", "CA", 0)
    with pytest.raises(ValueError, match=r"CA.*0 audited positives"):
        run_b3(_config(zero_tables, rounds=1), tmp_path / "zero_out")
    low_tables = _copy_and_set_state_positives(tables, tmp_path / "low", "CA", 3)
    low_out = tmp_path / "low_out"
    run_b3(_config(low_tables, rounds=1), low_out)
    summary = json.loads((low_out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["models"]["CA"]["positives"] == 3
    assert summary["models"]["CA"]["low_positive_warning"] is True


def test_output_guard_rejects_b1_b2_paths_and_frozen_models(completed_run, tmp_path):
    tables, _out, _cfg, _metrics = completed_run
    for name in ("b1_forbidden", "b2_forbidden"):
        with pytest.raises(ValueError, match="B1/B2"):
            run_b3(_config(tables), tmp_path / name / "run")
    existing = tmp_path / "existing"
    (existing / "models").mkdir(parents=True)
    (existing / "models" / "direct.json").write_text("frozen", encoding="utf-8")
    with pytest.raises(ValueError, match="B1/B2"):
        run_b3(_config(tables), existing)


def test_rerun_determinism(completed_run, tmp_path):
    _tables, first, cfg, _metrics = completed_run
    second = tmp_path / "rerun"
    run_b3(cfg, second)
    first_scores = pd.read_parquet(first / "local_scores_test.parquet")
    second_scores = pd.read_parquet(second / "local_scores_test.parquet")
    for state in STATES:
        assert np.array_equal(first_scores[f"score_{state}"], second_scores[f"score_{state}"])
        assert sha256_file(first / "models" / f"local_{state}.json") == sha256_file(
            second / "models" / f"local_{state}.json"
        )
    assert np.array_equal(
        pd.read_parquet(first / "centralized_test_predictions.parquet")["score"],
        pd.read_parquet(second / "centralized_test_predictions.parquet")["score"],
    )
    assert sha256_file(first / "models" / "centralized.json") == sha256_file(
        second / "models" / "centralized.json"
    )


def test_config_loader(tmp_path, monkeypatch):
    monkeypatch.setenv("B3_TABLES", str(tmp_path / "tables"))
    good = tmp_path / "good.yaml"
    good.write_text("run_name: x\ntables: ${B3_TABLES}\n", encoding="utf-8")
    assert load_b3_config(good).tables == str(tmp_path / "tables")
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text("run_name: x\ntables: x\nsurprise: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_b3_config(unknown)
    unresolved = tmp_path / "unresolved.yaml"
    unresolved.write_text("run_name: x\ntables: ${MISSING_B3_VAR}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unresolved"):
        load_b3_config(unresolved)
    topology = tmp_path / "topology.yaml"
    topology.write_text("run_name: x\ntables: x\ntopology: office25_hash\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only topology 'state5'"):
        load_b3_config(topology)
