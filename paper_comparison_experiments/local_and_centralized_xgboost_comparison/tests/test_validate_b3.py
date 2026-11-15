from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from b3_config import B3Config
from contract_utils import feature_names_sha256 as runner_feature_hash
from contract_utils import key_sha256 as runner_key_hash
from local_central_b3 import run_b3
from synth_release import STATES, YEARS, make_release
from taxsyn_fl.clients import assign_clients
from taxsyn_fl.config import ReleaseExpect
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS
from taxsyn_fl.history import add_causal_history
from validate_b3 import feature_names_sha256, key_sha256, main, validate_run


CHECK_NAMES = [
    "artifacts_present", "manifest_checksums", "phase_isolation",
    "contract_and_split_counts", "training_rows_are_operational_audits",
    "labels_and_weights", "local_isolation_and_counts", "no_leakage",
    "model_artifacts", "models_reproduce_scores", "metrics_recomputed",
    "independent_retrain",
]


def _prepared(tables: Path):
    panel = load_panel(tables)
    panel, features = add_causal_history(panel, FULL54, MONETARY_FOR_DELTAS)
    masks = prospective_masks(panel)
    splits = {name: panel.loc[mask].copy() for name, mask in masks.items()}
    for split in splits.values():
        split["client_id"] = assign_clients(split, "state5")
    return splits, features


def _contract(tables: Path) -> dict:
    splits, features = _prepared(tables)
    train = splits["train"]
    audited = train.loc[operational_audit_mask(train)]
    by_client = {}
    for state in STATES:
        selected = audited["client_id"].astype(str) == state
        by_client[state] = {
            "rows": int(selected.sum()),
            "positives": int(audited.loc[selected, "observed_positive_gap"].sum()),
        }
    return {
        "rows": {name: len(splits[name]) for name in ("train", "validation", "test")},
        "feature_count": len(features),
        "feature_names_sha256": runner_feature_hash(features),
        "train_keys_sha256": runner_key_hash(train),
        "test_keys_sha256": runner_key_hash(splits["test"]),
        "audited_rows": len(audited),
        "audited_positives": int(audited["observed_positive_gap"].sum()),
        "audited_by_client": by_client,
        "clients": STATES,
    }


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    tables = make_release(tmp_path_factory.mktemp("b3_validator_release"))
    discovery = tmp_path_factory.mktemp("b3_validator_discovery")
    discovery_config = B3Config(
        run_name="b3_validator_discovery", tables=str(tables), rounds=1,
        release=ReleaseExpect(
            release_id="release_synthetic_test", tax_units=1500, rows=1500 * 7,
            states=STATES, years=YEARS,
        ),
    )
    run_b3(discovery_config, discovery)
    data_contract = json.loads((discovery / "data_contract.json").read_text(encoding="utf-8"))
    contract = {
        "rows": data_contract["rows"],
        "feature_count": data_contract["feature_count"],
        "feature_names_sha256": data_contract["feature_names_sha256"],
        "train_keys_sha256": data_contract["train_keys_sha256"],
        "test_keys_sha256": data_contract["test_keys_sha256"],
        "audited_rows": data_contract["operational_audits_train"],
        "audited_positives": data_contract["operational_audit_positives_train"],
        "audited_by_client": {
            state: {
                "rows": data_contract["operational_audit_by_client"][state]["rows"],
                "positives": data_contract["operational_audit_by_client"][state]["positives"],
            }
            for state in STATES
        },
        "clients": data_contract["clients"],
    }
    config = B3Config(
        run_name="b3_validator_synthetic",
        tables=str(tables),
        rounds=2,
        release=ReleaseExpect(
            release_id="release_synthetic_test", tax_units=1500, rows=1500 * 7,
            states=STATES, years=YEARS,
        ),
        contract=contract,
    )
    output = tmp_path_factory.mktemp("b3_validator_run")
    run_b3(config, output)
    return tables, output


def _copy_run(completed_run, tmp_path: Path) -> tuple[Path, Path]:
    tables, source = completed_run
    destination = tmp_path / "tampered"
    shutil.copytree(source, destination)
    return tables, destination


def _failed(report: dict, name: str) -> bool:
    return not next(check for check in report["checks"] if check["name"] == name)["passed"]


def _refresh_manifest(run: Path, relative: str) -> None:
    path = run / relative
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][relative] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_clean_run_passes_all_twelve_checks_including_retrain(completed_run):
    tables, run = completed_run
    report = validate_run(run, tables)
    assert report["passed"] is True
    assert [check["name"] for check in report["checks"]] == CHECK_NAMES
    assert next(c for c in report["checks"] if c["name"] == "independent_retrain")["detail"] == (
        "skipped (not requested)"
    )
    retrained = validate_run(run, tables, retrain=True)
    assert retrained["passed"] is True


def test_changed_local_weight_fails_labels_and_weights(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "training_rows.parquet")
    rows.loc[0, "weight_local"] += 1
    rows.to_parquet(run / "training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "labels_and_weights")


def test_unaudited_row_fails_operational_audits(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "training_rows.parquet")
    splits, _ = _prepared(tables)
    unaudited = splits["train"].loc[~operational_audit_mask(splits["train"])].iloc[0]
    extra = pd.DataFrame([{
        "tax_unit_id": unaudited["tax_unit_id"], "tax_year": unaudited["tax_year"],
        "state": unaudited["state"], "client_id": unaudited["client_id"],
        "observed_label": unaudited["observed_positive_gap"],
        "propensity": unaudited["operational_selection_probability"],
        "weight_local": 1.0, "weight_central": 1.0,
    }])
    pd.concat([rows, extra], ignore_index=True).to_parquet(run / "training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "training_rows_are_operational_audits")


def test_flipped_label_fails_labels_and_weights(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "training_rows.parquet")
    rows.loc[0, "observed_label"] = 1 - rows.loc[0, "observed_label"]
    rows.to_parquet(run / "training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "labels_and_weights")


def test_changed_model_byte_fails_manifest_and_model(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    model = run / "models" / "local_CA.json"
    model.write_bytes(model.read_bytes() + b" ")
    report = validate_run(run, tables)
    assert _failed(report, "manifest_checksums")
    assert _failed(report, "model_artifacts")


def test_changed_score_fails_model_reproduction(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    scores = pd.read_parquet(run / "local_scores_test.parquet")
    scores.loc[0, "score_NY"] += 0.1
    scores.to_parquet(run / "local_scores_test.parquet", index=False)
    assert _failed(validate_run(run, tables), "models_reproduce_scores")


@pytest.mark.parametrize("field", ["own", "cross"])
def test_changed_local_metric_fails_recomputation(completed_run, tmp_path, field):
    tables, run = _copy_run(completed_run, tmp_path)
    path = run / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if field == "own":
        metrics["local"]["own_state"]["NY"]["auprc"] += 0.01
    else:
        metrics["local"]["cross_state_auprc"]["CA"]["NY"] += 0.01
    path.write_text(json.dumps(metrics), encoding="utf-8")
    assert _failed(validate_run(run, tables), "metrics_recomputed")


def test_student_model_fails_phase_isolation(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    shutil.copy2(run / "models" / "centralized.json", run / "models" / "student.json")
    assert _failed(validate_run(run, tables), "phase_isolation")


def test_bad_summary_count_fails_local_isolation(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    path = run / "training_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["models"]["FL"]["training_rows"] += 1
    path.write_text(json.dumps(summary), encoding="utf-8")
    assert _failed(validate_run(run, tables), "local_isolation_and_counts")


def test_latent_training_column_fails_no_leakage(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    rows = pd.read_parquet(run / "training_rows.parquet")
    rows["latent_x"] = 0
    rows.to_parquet(run / "training_rows.parquet", index=False)
    assert _failed(validate_run(run, tables), "no_leakage")


def test_swapped_local_model_fails_scores_and_retrain(completed_run, tmp_path):
    tables, run = _copy_run(completed_run, tmp_path)
    shutil.copy2(run / "models" / "local_FL.json", run / "models" / "local_CA.json")
    _refresh_manifest(run, "models/local_CA.json")
    report = validate_run(run, tables, retrain=True)
    assert _failed(report, "models_reproduce_scores")
    assert _failed(report, "independent_retrain")


def test_cli_writes_report_and_returns_status(completed_run, tmp_path):
    tables, clean = completed_run
    output = tmp_path / "report.json"
    assert main(["--run-dir", str(clean), "--tables", str(tables), "--out", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["passed"] is True
    bad = tmp_path / "bad"
    shutil.copytree(clean, bad)
    (bad / "models" / "student.json").write_text("foreign", encoding="utf-8")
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
