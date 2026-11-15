from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import direct_b2
from contract_utils import feature_names_sha256 as runner_feature_hash
from contract_utils import key_sha256 as runner_key_hash
from direct_b2 import run_direct_b2
from direct_config import DirectConfig
from synth_release import STATES, YEARS, make_release, pooled_trainer
from taxsyn_fl.config import ReleaseExpect
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.fed_runtime import ProcRecord
from validate_direct import (
    feature_names_sha256,
    key_sha256,
    main,
    validate_run,
)


CHECK_NAMES = [
    "artifacts_present", "manifest_checksums", "phase_isolation",
    "contract_and_split_counts", "training_rows_are_operational_audits",
    "labels_and_weights", "no_leakage", "model_artifact",
    "model_reproduces_predictions", "predictions_and_metrics", "runtime_clean",
    "single_federated_job",
]


def _config(tables: Path, contract: dict | None = None) -> DirectConfig:
    return DirectConfig(
        run_name="direct_validator_synthetic",
        tables=str(tables),
        rounds=3,
        release=ReleaseExpect(
            release_id="release_synthetic_test",
            tax_units=1500,
            rows=1500 * 7,
            states=STATES,
            years=YEARS,
        ),
        contract=contract or {},
    )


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


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    tables = make_release(tmp_path_factory.mktemp("validator_release"))
    discovery = tmp_path_factory.mktemp("validator_discovery")
    original = direct_b2.train_federated_job
    try:
        direct_b2.train_federated_job = _recording_pooled_trainer([])
        run_direct_b2(_config(tables), discovery)
        data_contract = json.loads((discovery / "data_contract.json").read_text())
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
        output = tmp_path_factory.mktemp("validator_run")
        direct_b2.train_federated_job = _recording_pooled_trainer([])
        run_direct_b2(_config(tables, contract), output)
    finally:
        direct_b2.train_federated_job = original
    return tables, output


def _failed(report: dict, name: str) -> bool:
    return not next(check for check in report["checks"] if check["name"] == name)["passed"]


def _copy_run(completed_run, tmp_path: Path) -> tuple[Path, Path]:
    tables, source = completed_run
    destination = tmp_path / "tampered"
    shutil.copytree(source, destination)
    return tables, destination


def test_clean_run_passes_all_twelve_checks(completed_run):
    tables, run = completed_run
    report = validate_run(run, tables)
    assert report["passed"] is True
    assert [check["name"] for check in report["checks"]] == CHECK_NAMES
    assert all(check["passed"] for check in report["checks"])


def test_changed_weight_fails_labels_and_weights(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "direct_training_rows.parquet")
    rows.loc[0, "weight"] += 1
    rows.to_parquet(run / "direct_training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "labels_and_weights")


def test_unaudited_row_fails_operational_audits(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "direct_training_rows.parquet")
    panel = load_panel(tables)
    train = panel.loc[prospective_masks(panel)["train"]].copy()
    unaudited = train.loc[~operational_audit_mask(train)].iloc[0]
    extra = pd.DataFrame([{
        "tax_unit_id": unaudited["tax_unit_id"],
        "tax_year": unaudited["tax_year"],
        "state": unaudited["state"],
        "client_id": unaudited["state"],
        "observed_label": unaudited["observed_positive_gap"],
        "propensity": unaudited["operational_selection_probability"],
        "weight": 1.0,
    }])
    pd.concat([rows, extra], ignore_index=True).to_parquet(
        run / "direct_training_rows.parquet", index=False
    )
    assert _failed(validate_run(run, tables), "training_rows_are_operational_audits")


def test_flipped_label_fails_labels_and_weights(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "direct_training_rows.parquet")
    rows.loc[0, "observed_label"] = 1 - rows.loc[0, "observed_label"]
    rows.to_parquet(run / "direct_training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "labels_and_weights")


def test_changed_model_byte_fails_manifest_and_model(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    model = run / "models" / "direct.json"
    model.write_bytes(model.read_bytes() + b" ")
    report = validate_run(run, tables)
    assert _failed(report, "manifest_checksums")
    assert _failed(report, "model_artifact")


def test_changed_prediction_fails_reproduction(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    predictions = pd.read_parquet(run / "test_predictions.parquet")
    predictions.loc[0, "score"] = min(1.0, predictions.loc[0, "score"] + 0.1)
    predictions.to_parquet(run / "test_predictions.parquet", index=False)
    assert _failed(validate_run(run, tables), "model_reproduces_predictions")


def test_changed_metric_fails_predictions_and_metrics(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    path = run / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["test_latent"]["auprc"] = 0.99
    path.write_text(json.dumps(metrics), encoding="utf-8")
    assert _failed(validate_run(run, tables), "predictions_and_metrics")


def test_missing_training_client_fails_audit_set(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "direct_training_rows.parquet")
    rows = rows.loc[rows["client_id"] != rows["client_id"].iloc[0]]
    rows.to_parquet(run / "direct_training_rows.parquet", index=False)
    report = validate_run(run, tables)
    assert _failed(report, "contract_and_split_counts") or _failed(
        report, "training_rows_are_operational_audits"
    )


def test_student_model_fails_phase_isolation(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    shutil.copy2(run / "models" / "direct.json", run / "models" / "student.json")
    assert _failed(validate_run(run, tables), "phase_isolation")


def test_orphan_record_fails_runtime_clean(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    path = run / "direct_training.json"
    training = json.loads(path.read_text())
    training["job"]["orphans_after_cleanup"] = 1
    path.write_text(json.dumps(training), encoding="utf-8")
    assert _failed(validate_run(run, tables), "runtime_clean")


def test_latent_training_column_fails_no_leakage(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "direct_training_rows.parquet")
    rows["latent_x"] = 0
    rows.to_parquet(run / "direct_training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "no_leakage")


def test_bad_feature_hash_fails_contract(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    path = run / "run_config.json"
    config = json.loads(path.read_text())
    config["contract"]["feature_names_sha256"] = "wrong"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert _failed(validate_run(run, tables), "contract_and_split_counts")


def test_cli_writes_report_and_returns_status(completed_run, tmp_path):
    tables, clean = completed_run
    report_path = tmp_path / "validation_report.json"
    assert main(["--run-dir", str(clean), "--tables", str(tables), "--out", str(report_path)]) == 0
    assert json.loads(report_path.read_text())["passed"] is True

    bad = tmp_path / "cli_bad"
    shutil.copytree(clean, bad)
    (bad / "models" / "student.json").write_text("Phase B1", encoding="utf-8")
    assert main(["--run-dir", str(bad), "--tables", str(tables)]) == 1
    assert (bad / "validation_report.json").is_file()


def test_local_hash_helpers_agree_with_contract_utils():
    names = ["alpha", "beta", "gamma__lag1"]
    frame = pd.DataFrame({
        "tax_unit_id": ["T2", "T1", "T1"],
        "tax_year": [2020, 2019, 2020],
    })
    assert feature_names_sha256(names) == runner_feature_hash(names)
    assert key_sha256(frame) == runner_key_hash(frame)
