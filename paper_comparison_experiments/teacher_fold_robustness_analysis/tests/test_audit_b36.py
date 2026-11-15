from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from audit_b36 import CHECK_NAMES, audit, main
from taxsyn_fl.folds import balanced_audit_folds
from taxsyn_fl.manifest import sha256_file


SEEDS = (20260819, 20260820, 20260821)
TRAINING_SEED = 20260819
FEATURES = [f"feature_{number:03d}" for number in range(141)]
ENVIRONMENT = {
    "python": "3.11.9",
    "platform": "fixture-os",
    "numpy": "2.1.0",
    "pandas": "2.2.0",
    "xgboost": "3.1.2",
    "xgboost_USE_FEDERATED": True,
    "xgboost_USE_OPENMP": True,
}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _job() -> dict[str, object]:
    return {"status": "ok", "orphans_after_cleanup": 0}


def _model(path: Path, identity: str) -> None:
    _write_json(path, {
        "learner": {"attributes": {}, "feature_names": FEATURES},
        "fixture_identity": identity,
    })


def _base_pseudo() -> pd.DataFrame:
    # Production-sized audit population, but with only the columns the audit needs.
    audited_rows = []
    for number in range(2360):
        audited_rows.append({
            "tax_unit_id": number,
            "tax_year": 2019 + number % 4,
            "client_id": f"client_{number % 5}",
            "audited": True,
            "observed_label": int(number < 47),
        })
    unaudited_rows = [{
        "tax_unit_id": 10000 + number,
        "tax_year": 2019 + number % 4,
        "client_id": f"client_{number % 5}",
        "audited": False,
        "observed_label": np.nan,
    } for number in range(20)]
    return pd.DataFrame(audited_rows + unaudited_rows)


def _with_folds(base: pd.DataFrame, seed: int) -> pd.DataFrame:
    frame = base.copy()
    audited = frame["audited"].astype(bool)
    source = frame.loc[audited, ["client_id", "observed_label"]].rename(
        columns={"observed_label": "observed_positive_gap"}
    )
    folds = balanced_audit_folds(
        source.reset_index(drop=True), "client_id", "observed_positive_gap", n_folds=5, seed=seed,
    )
    frame["audit_fold"] = -1
    frame.loc[audited, "audit_fold"] = folds
    frame["audit_fold"] = frame["audit_fold"].astype("int16")
    return frame


def _frozen(run: Path, frame: pd.DataFrame) -> None:
    run.mkdir(parents=True)
    frame.to_parquet(run / "pseudo_targets.parquet", index=False)
    _write_json(run / "run_manifest.json", {"artifacts": {
        "pseudo_targets.parquet": {
            "sha256": sha256_file(run / "pseudo_targets.parquet"),
            "bytes": (run / "pseudo_targets.parquet").stat().st_size,
        }
    }})


@pytest.fixture()
def tree(tmp_path: Path) -> dict[str, Path]:
    outputs = tmp_path / "outputs"
    b1 = tmp_path / "frozen_b1"
    b2 = tmp_path / "frozen_b2"
    base = _base_pseudo()
    original = _with_folds(base, TRAINING_SEED)
    _frozen(b1, original)
    b2.mkdir()
    (b2 / "frozen.txt").write_text("frozen B2", encoding="utf-8")
    _write_json(b2 / "run_manifest.json", {"artifacts": {
        "frozen.txt": {"sha256": sha256_file(b2 / "frozen.txt")}
    }})

    config = tmp_path / "fold_seeds.yaml"
    config.write_text(yaml.safe_dump({
        "fold_seeds": list(SEEDS), "training_seed": TRAINING_SEED,
        "n_folds": 5, "method": "cf_fsd", "config": "unused.yaml",
    }), encoding="utf-8")

    prediction_keys = pd.DataFrame({
        "tax_unit_id": range(50_000, 50_020),
        "tax_year": [2024, 2025] * 10,
        "score": np.linspace(0.01, 0.99, 20),
    })
    common_config = {
        "seed": TRAINING_SEED, "folds": 5, "tables": "ignored/path",
        "teacher_rounds": 3, "student_rounds": 3, "xgb_params": {"eta": 0.1},
    }
    contract = {
        "feature_count": 141, "feature_names": FEATURES,
        "source_path": "ignored/path", "created_utc": "ignored",
    }
    for seed in SEEDS:
        run = outputs / f"fold_seed_{seed}"
        (run / "models").mkdir(parents=True, exist_ok=True)
        pseudo = _with_folds(base, seed)
        pseudo.to_parquet(run / "pseudo_targets.parquet", index=False)
        prediction_keys.to_parquet(run / "test_predictions.parquet", index=False)
        _write_json(run / "run_config.json", common_config)
        _write_json(run / "data_contract.json", contract)
        teachers = []
        fold_counts = {}
        for fold in range(5):
            model = run / "models" / f"teacher_fold{fold}.json"
            _model(model, f"teacher-{seed}-{fold}")
            held = pseudo.loc[pseudo["audited"] & (pseudo["audit_fold"] == fold)]
            positives = int(held["observed_label"].sum())
            fold_counts[str(fold)] = {"rows": len(held), "positives": positives}
            teachers.append({
                "fold": fold, "held_out_fold_excluded": fold,
                "held_out_audited_rows": len(held),
                "training_audited_rows": 2360 - len(held),
                "seed": TRAINING_SEED,
                "params": {"seed": TRAINING_SEED, "eta": 0.1},
                "sha256": sha256_file(model), "job": _job(),
            })
        _write_json(run / "teachers.json", teachers)
        _model(run / "models" / "student.json", f"student-{seed}")
        _write_json(run / "run_manifest.json", {
            "config": common_config, "environment": ENVIRONMENT,
            "student_job": _job(), "artifacts": {},
        })
        _write_json(run / "fold_assignment.json", {
            "fold_seed": seed, "training_seed": TRAINING_SEED, "fold_counts": fold_counts,
        })
        _write_json(run / "fold_record.json", {
            "fold_seed": seed, "training_seed": TRAINING_SEED,
            "status": "PASS", "validation_passed": True,
        })
        _write_json(run / "validation_report.json", {"passed": True})
        _write_json(run / "metrics.json", {"test_latent": {"auprc": 0.25}})
    return {"outputs": outputs, "b1": b1, "b2": b2, "config": config, "root": tmp_path}


def _audit(tree: dict[str, Path]) -> dict:
    return audit(tree["outputs"], tree["b1"], tree["b2"], config=tree["config"])


def _failed(report: dict) -> set[str]:
    return {item["name"] for item in report["checks"] if not item["passed"]}


def test_valid_fake_tree_passes_all_checks(tree):
    report = _audit(tree)
    assert report["passed"] is True
    assert [item["name"] for item in report["checks"]] == list(CHECK_NAMES)
    skipped = next(x for x in report["checks"] if x["name"] == "original_seed_matches_b35")
    assert "skipped" in skipped["detail"]


def test_training_seed_tamper(tree):
    path = tree["outputs"] / f"fold_seed_{SEEDS[1]}" / "teachers.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value[0]["seed"] += 1
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"training_seed_fixed"}


def test_audit_fold_tamper_hits_recomputation_original_and_validity(tree):
    run = tree["outputs"] / f"fold_seed_{TRAINING_SEED}"
    path = run / "pseudo_targets.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "audit_fold"] = 7
    frame.to_parquet(path, index=False)
    # Keep the teacher metadata internally consistent, isolating the invalid fold
    # domain from the independent exclusion check.
    teachers = json.loads((run / "teachers.json").read_text(encoding="utf-8"))
    assignment = json.loads((run / "fold_assignment.json").read_text(encoding="utf-8"))
    for fold in range(5):
        held = frame.loc[frame["audited"] & (frame["audit_fold"] == fold)]
        teachers[fold]["held_out_audited_rows"] = len(held)
        teachers[fold]["training_audited_rows"] = 2360 - len(held)
        assignment["fold_counts"][str(fold)] = {
            "rows": len(held), "positives": int(held["observed_label"].sum()),
        }
    _write_json(run / "teachers.json", teachers)
    _write_json(run / "fold_assignment.json", assignment)
    assert _failed(_audit(tree)) == {
        "fold_seed_recomputation", "original_seed_equals_frozen_b1", "fold_validity",
    }


def test_identical_fold_seeds_are_detected(tree):
    first = tree["outputs"] / f"fold_seed_{SEEDS[0]}"
    second = tree["outputs"] / f"fold_seed_{SEEDS[1]}"
    shutil.copyfile(first / "pseudo_targets.parquet", second / "pseudo_targets.parquet")
    for fold in range(5):
        shutil.copyfile(first / "models" / f"teacher_fold{fold}.json", second / "models" / f"teacher_fold{fold}.json")
    shutil.copyfile(first / "models" / "student.json", second / "models" / "student.json")
    teachers = json.loads((second / "teachers.json").read_text(encoding="utf-8"))
    for fold in range(5):
        teachers[fold]["sha256"] = sha256_file(second / "models" / f"teacher_fold{fold}.json")
    _write_json(second / "teachers.json", teachers)
    assert _failed(_audit(tree)) == {
        "fold_seed_recomputation", "folds_differ_across_seeds", "fold_seed_has_effect",
    }


def test_teacher_count_tamper(tree):
    path = tree["outputs"] / f"fold_seed_{SEEDS[1]}" / "teachers.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value[2]["held_out_audited_rows"] += 1
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"teacher_exclusion"}


def test_hyperparameter_tamper(tree):
    path = tree["outputs"] / f"fold_seed_{SEEDS[1]}" / "run_config.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["xgb_params"]["eta"] = 0.2
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"only_fold_seed_varies"}


def test_environment_tamper(tree):
    path = tree["outputs"] / f"fold_seed_{SEEDS[1]}" / "run_manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["environment"]["xgboost"] = "0.0.0"
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"environment_constant"}


def test_equal_teacher_hash_with_different_held_out_sets(tree):
    first = tree["outputs"] / f"fold_seed_{SEEDS[0]}" / "models" / "teacher_fold0.json"
    run = tree["outputs"] / f"fold_seed_{SEEDS[1]}"
    second = run / "models" / "teacher_fold0.json"
    shutil.copyfile(first, second)
    teachers = json.loads((run / "teachers.json").read_text(encoding="utf-8"))
    teachers[0]["sha256"] = sha256_file(second)
    _write_json(run / "teachers.json", teachers)
    assert _failed(_audit(tree)) == {"fold_seed_has_effect"}


def test_validation_false(tree):
    path = tree["outputs"] / f"fold_seed_{SEEDS[1]}" / "validation_report.json"
    _write_json(path, {"passed": False})
    assert _failed(_audit(tree)) == {"completion_and_validation"}


def test_frozen_file_tamper(tree):
    (tree["b2"] / "frozen.txt").write_text("tampered", encoding="utf-8")
    assert _failed(_audit(tree)) == {"frozen_untouched"}


def test_missing_declared_directory(tree):
    shutil.rmtree(tree["outputs"] / f"fold_seed_{SEEDS[-1]}")
    assert _failed(_audit(tree)) == {"declared_fold_seeds"}


def test_cli_exit_codes_and_always_writes_json(tree, capsys):
    output = tree["root"] / "reports" / "audit.json"
    args = [
        "--outputs-dir", str(tree["outputs"]), "--frozen-b1", str(tree["b1"]),
        "--frozen-b2", str(tree["b2"]), "--config", str(tree["config"]),
        "--out", str(output),
    ]
    assert main(args) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["passed"] is True
    assert len(capsys.readouterr().out.strip().splitlines()) == len(CHECK_NAMES)
    _write_json(tree["outputs"] / f"fold_seed_{SEEDS[0]}" / "validation_report.json", {"passed": False})
    assert main(args) == 1
    assert json.loads(output.read_text(encoding="utf-8"))["passed"] is False


def test_cli_refuses_out_inside_any_input(tree):
    with pytest.raises(SystemExit) as exc:
        main([
            "--outputs-dir", str(tree["outputs"]), "--frozen-b1", str(tree["b1"]),
            "--frozen-b2", str(tree["b2"]), "--config", str(tree["config"]),
            "--out", str(tree["b2"] / "audit.json"),
        ])
    assert exc.value.code == 2
