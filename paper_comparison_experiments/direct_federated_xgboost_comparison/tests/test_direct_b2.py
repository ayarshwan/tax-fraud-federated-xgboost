from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import direct_b2
import taxsyn_fl.direct as historical
from contract_utils import key_sha256
from derive_expected_contract import main as derive_main
from direct_b2 import ContractError, run_direct_b2
from direct_config import DirectConfig, load_direct_config
from synth_release import STATES, YEARS, make_release, pooled_trainer
from taxsyn_fl.clients import assign_clients
from taxsyn_fl.config import ReleaseExpect
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS
from taxsyn_fl.history import add_causal_history
from taxsyn_fl.manifest import sha256_file


def config_for(tables: Path, *, contract: dict | None = None, rounds: int = 4) -> DirectConfig:
    return DirectConfig(
        run_name="direct_synthetic",
        tables=str(tables),
        rounds=rounds,
        release=ReleaseExpect(
            release_id="release_synthetic_test",
            tax_units=1500,
            rows=1500 * 7,
            states=STATES,
            years=YEARS,
        ),
        contract=contract or {},
    )


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    tables = make_release(tmp_path_factory.mktemp("release"))
    out = tmp_path_factory.mktemp("direct_out")
    calls: list = []
    original = direct_b2.train_federated_job
    direct_b2.train_federated_job = pooled_trainer(calls)
    try:
        cfg = config_for(tables)
        metrics = run_direct_b2(cfg, out)
    finally:
        direct_b2.train_federated_job = original
    return tables, out, cfg, metrics, calls


def test_end_to_end_artifacts_manifest_and_single_job(completed_run):
    _tables, out, cfg, _metrics, calls = completed_run
    expected = {
        "models/direct.json", "test_predictions.parquet", "direct_training_rows.parquet",
        "metrics.json", "direct_training.json", "data_contract.json", "run_config.json",
        "run_manifest.json",
    }
    assert all((out / name).exists() for name in expected)
    assert len(calls) == 1
    call = calls[0]
    assert call["clients"] == 5 and call["rounds"] == cfg.rounds
    assert call["params"]["objective"] == "binary:logistic"
    assert call["params"]["scale_pos_weight"] == 1.0
    assert call["params"]["seed"] == 20260819
    assert list(pd.read_parquet(out / "test_predictions.parquet").columns) == [
        "tax_unit_id", "tax_year", "state", "client_id", "latent_positive_gap",
        "true_tax_gap_amount", "panel_weight", "score",
    ]
    training = json.loads((out / "direct_training.json").read_text(encoding="utf-8"))
    assert training["number_of_trees"] == cfg.rounds
    assert set(training["clients"]) == set(STATES)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["global_model"] == "models/direct.json"
    for relative, record in manifest["artifacts"].items():
        assert sha256_file(out / relative) == record["sha256"]


def test_training_rows_are_exact_operational_audits_with_historical_weights(completed_run):
    tables, out, _cfg, _metrics, _calls = completed_run
    panel = load_panel(tables)
    panel, _ = add_causal_history(panel, FULL54, MONETARY_FOR_DELTAS)
    train = panel.loc[prospective_masks(panel)["train"]].copy()
    train["client_id"] = assign_clients(train, "state5")
    mask = operational_audit_mask(train).to_numpy()
    audited = train.loc[mask].copy()
    actual = pd.read_parquet(out / "direct_training_rows.parquet")
    assert list(actual.columns) == [
        "tax_unit_id", "tax_year", "state", "client_id", "observed_label", "propensity", "weight"
    ]
    assert actual[["tax_unit_id", "tax_year"]].reset_index(drop=True).equals(
        audited[["tax_unit_id", "tax_year"]].reset_index(drop=True)
    )
    assert np.array_equal(actual["observed_label"], audited["observed_positive_gap"])
    propensity = audited["operational_selection_probability"].to_numpy(float)
    raw = 1 / np.clip(propensity, 1e-6, 1)
    expected_weight = np.minimum(raw, np.quantile(raw, 0.975))
    assert np.allclose(actual["weight"], expected_weight, atol=0, rtol=0)
    assert np.allclose(actual["propensity"], propensity, atol=0, rtol=0)
    assert len(actual) == int(mask.sum())
    assert audited["audit_selected"].astype(bool).all()
    assert not audited["selection_channel"].str.lower().str.contains("research|random").any()


def test_equivalent_to_historical_direct(completed_run, tmp_path, monkeypatch):
    tables, b2_out, cfg, b2_metrics, _calls = completed_run
    double = pooled_trainer([])

    def old_signature(client_arrays, params, rounds, out_model, tls=None, **kwargs):
        return double(client_arrays, params, rounds, out_model, tls=tls, **kwargs)[0]

    monkeypatch.setattr(historical, "train_federated", old_signature)
    old_out = tmp_path / "historical"
    old_metrics = historical.run_direct(
        tables,
        old_out,
        topology="state5",
        rounds=cfg.rounds,
        teacher_pos_scale=cfg.pos_scale,
    )
    new_scores = pd.read_parquet(b2_out / "test_predictions.parquet")["score"].to_numpy()
    old_scores = pd.read_parquet(old_out / "test_predictions.parquet")["score"].to_numpy()
    assert np.allclose(new_scores, old_scores, atol=1e-9, rtol=0)
    assert b2_metrics["test_latent"]["auprc"] == pytest.approx(
        old_metrics["test_latent"]["auprc"], abs=1e-9
    )


@pytest.mark.parametrize("field,bad", [
    ("feature_names_sha256", "bad-feature-hash"),
    ("train_keys_sha256", "bad-train-hash"),
    ("audited_rows", -1),
])
def test_contract_mismatches_are_named_and_contract_is_written(
    completed_run, tmp_path, monkeypatch, field, bad
):
    tables, _out, _cfg, _metrics, _calls = completed_run
    cfg = config_for(tables, contract={field: bad})
    called = []
    monkeypatch.setattr(direct_b2, "train_federated_job", pooled_trainer(called))
    destination = tmp_path / field
    with pytest.raises(ContractError, match=field):
        run_direct_b2(cfg, destination)
    check = json.loads((destination / "data_contract.json").read_text())["contract_check"]
    assert check["passed"] is False and any(field in item for item in check["mismatches"])
    assert called == []


def test_safety_guard_rejects_phase_b1_output(completed_run, tmp_path):
    tables, _out, _cfg, _metrics, _calls = completed_run
    b1 = tmp_path / "existing"
    (b1 / "models").mkdir(parents=True)
    (b1 / "models" / "student.json").write_text("frozen", encoding="utf-8")
    with pytest.raises(ValueError, match="Phase B1"):
        run_direct_b2(config_for(tables), b1)
    with pytest.raises(ValueError, match="Phase B1-looking"):
        run_direct_b2(config_for(tables), tmp_path / "b1_forbidden" / "direct")


def test_rerun_is_deterministic(completed_run, tmp_path, monkeypatch):
    _tables, first, cfg, first_metrics, _calls = completed_run
    monkeypatch.setattr(direct_b2, "train_federated_job", pooled_trainer([]))
    second = tmp_path / "rerun"
    second_metrics = run_direct_b2(cfg, second)
    first_scores = pd.read_parquet(first / "test_predictions.parquet")["score"].to_numpy()
    second_scores = pd.read_parquet(second / "test_predictions.parquet")["score"].to_numpy()
    assert np.array_equal(first_scores, second_scores)
    assert first_metrics["test_latent"]["auprc"] == second_metrics["test_latent"]["auprc"]


def test_config_loader_expands_environment_and_rejects_bad_input(tmp_path, monkeypatch):
    monkeypatch.setenv("B2_TABLES", str(tmp_path / "tables"))
    good = tmp_path / "good.yaml"
    good.write_text("run_name: x\ntables: ${B2_TABLES}\n", encoding="utf-8")
    assert load_direct_config(good).tables == str(tmp_path / "tables")
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text("run_name: x\ntables: x\nsurprise: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_direct_config(unknown)
    topology = tmp_path / "topology.yaml"
    topology.write_text("run_name: x\ntables: x\ntopology: office25_hash\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only topology 'state5'"):
        load_direct_config(topology)


def test_derived_contract_passes_a_fresh_run(completed_run, tmp_path, monkeypatch):
    tables, first, base_cfg, _metrics, _calls = completed_run
    b1 = tmp_path / "fake_b1"
    b1.mkdir()
    source_contract = json.loads((first / "data_contract.json").read_text(encoding="utf-8"))
    (b1 / "data_contract.json").write_text(json.dumps(source_contract), encoding="utf-8")
    panel = load_panel(tables)
    panel, _ = add_causal_history(panel, FULL54, MONETARY_FOR_DELTAS)
    train = panel.loc[prospective_masks(panel)["train"], ["tax_unit_id", "tax_year"]]
    train.reset_index(drop=True).to_parquet(b1 / "pseudo_targets.parquet", index=False)
    predictions = pd.read_parquet(first / "test_predictions.parquet")
    predictions.to_parquet(b1 / "test_predictions.parquet", index=False)
    derived = tmp_path / "derived.yaml"
    assert derive_main(["--b1-run", str(b1), "--tables", str(tables), "--out", str(derived)]) == 0
    contract = yaml.safe_load(derived.read_text(encoding="utf-8"))["contract"]
    assert contract["train_keys_sha256"] == key_sha256(train)
    monkeypatch.setattr(direct_b2, "train_federated_job", pooled_trainer([]))
    cfg = replace(base_cfg, contract=contract)
    run_direct_b2(cfg, tmp_path / "contract_run")


def test_deriver_refuses_to_write_inside_b1_run(completed_run, tmp_path):
    tables, _first, _cfg, _metrics, _calls = completed_run
    b1 = tmp_path / "b1"
    b1.mkdir()
    with pytest.raises(ValueError, match="refusing to write"):
        derive_main(
            ["--b1-run", str(b1), "--tables", str(tables), "--out", str(b1 / "contract.yaml")]
        )
