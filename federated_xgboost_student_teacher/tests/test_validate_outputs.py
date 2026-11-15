"""Independent post-hoc validation of CF-FSD run artifacts."""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

import taxsyn_fl.pipeline as pl
from taxsyn_fl.config import ReleaseExpect, RunConfig

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))

from test_pipeline_e2e import STATES, YEARS, _make_release, _pooled_trainer  # noqa: E402
from validate_outputs import main, validate_run  # noqa: E402


@pytest.fixture(scope="module")
def validated_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("validator-rel")
    tables = _make_release(root)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(pl, "train_federated_job", _pooled_trainer([]))
    config = RunConfig(
        run_name="validator",
        tables=str(tables),
        folds=3,
        teacher_rounds=8,
        student_rounds=8,
        seed=11,
        release=ReleaseExpect(
            release_id="release_synthetic_test",
            tax_units=1500,
            rows=1500 * 7,
            states=STATES,
            years=YEARS,
        ),
    )
    out = tmp_path_factory.mktemp("validator-out")
    pl.run_cf_fsd_config(config, out)
    yield out, tables
    monkeypatch.undo()


def _copy_run(validated_run, tmp_path: Path) -> tuple[Path, Path]:
    source, tables = validated_run
    target = tmp_path / "run"
    shutil.copytree(source, target)
    return target, tables


def _failed_names(report: dict) -> set[str]:
    return {item["name"] for item in report["checks"] if not item["passed"]}


def test_clean_run_passes_all_checks(validated_run):
    run, tables = validated_run
    report = validate_run(run, tables)
    assert report["passed"] is True
    assert [item["name"] for item in report["checks"]] == [
        "artifacts_present",
        "manifest_checksums",
        "row_alignment_and_ids",
        "audit_set_recomputed",
        "oof_rule",
        "teacher_did_not_train_on_own_fold",
        "pseudo_target_recomputed",
        "pseudo_target_bounds",
        "propensity_valid",
        "no_latent_in_training_features",
        "student_artifact",
        "prediction_file_sane",
        "models_reproduce_scores",
    ]


def test_replaced_teacher_model_fails_score_reproduction(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    shutil.copy2(
        run / "models" / "teacher_fold0.json", run / "models" / "teacher_fold1.json"
    )
    assert "models_reproduce_scores" in _failed_names(validate_run(run, tables))


def test_replaced_student_model_fails_score_reproduction(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    shutil.copy2(run / "models" / "teacher_fold0.json", run / "models" / "student.json")
    failed = _failed_names(validate_run(run, tables))
    assert "student_artifact" in failed
    assert "models_reproduce_scores" in failed


def test_tampered_oof_score_fails_oof_rule(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
    scores = pd.read_parquet(run / "teacher_scores.parquet")
    row = pseudo.index[pseudo["audited"]][0]
    own_fold = int(pseudo.loc[row, "audit_fold"])
    other_fold = (own_fold + 1) % 3
    pseudo.loc[row, "base_score"] = scores.loc[row, f"teacher_fold{other_fold}"]
    pseudo.to_parquet(run / "pseudo_targets.parquet", index=False)
    assert "oof_rule" in _failed_names(validate_run(run, tables))


def test_tampered_pseudo_target_fails_bounds(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
    pseudo.loc[0, "pseudo_target"] = 1.5
    pseudo.to_parquet(run / "pseudo_targets.parquet", index=False)
    assert "pseudo_target_bounds" in _failed_names(validate_run(run, tables))


def test_tampered_audit_flag_fails_recomputation(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
    pseudo.loc[0, "audited"] = not bool(pseudo.loc[0, "audited"])
    pseudo.to_parquet(run / "pseudo_targets.parquet", index=False)
    assert "audit_set_recomputed" in _failed_names(validate_run(run, tables))


def test_tampered_student_bytes_fail_manifest(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    model = run / "models" / "student.json"
    model.write_bytes(model.read_bytes() + b" ")
    assert "manifest_checksums" in _failed_names(validate_run(run, tables))


def test_unaudited_label_leak_fails_propensity_check(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
    row = pseudo.index[~pseudo["audited"]][0]
    pseudo.loc[row, "observed_label"] = 1.0
    pseudo.to_parquet(run / "pseudo_targets.parquet", index=False)
    assert "propensity_valid" in _failed_names(validate_run(run, tables))


def test_latent_training_column_fails_feature_check(validated_run, tmp_path):
    run, tables = _copy_run(validated_run, tmp_path)
    pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
    pseudo["latent_x"] = 0
    pseudo.to_parquet(run / "pseudo_targets.parquet", index=False)
    assert "no_latent_in_training_features" in _failed_names(validate_run(run, tables))


def test_cli_writes_report_and_returns_status(validated_run, tmp_path):
    clean, tables = validated_run
    clean_report = tmp_path / "clean-report.json"
    assert main(["--run-dir", str(clean), "--tables", str(tables), "--out", str(clean_report)]) == 0
    assert json.loads(clean_report.read_text(encoding="utf-8"))["passed"] is True

    tampered, _ = _copy_run(validated_run, tmp_path / "tampered")
    pseudo = pd.read_parquet(tampered / "pseudo_targets.parquet")
    pseudo.loc[0, "pseudo_target"] = 1.5
    pseudo.to_parquet(tampered / "pseudo_targets.parquet", index=False)
    bad_report = tmp_path / "bad-report.json"
    assert main(
        ["--run-dir", str(tampered), "--tables", str(tables), "--out", str(bad_report)]
    ) == 1
    assert json.loads(bad_report.read_text(encoding="utf-8"))["passed"] is False
