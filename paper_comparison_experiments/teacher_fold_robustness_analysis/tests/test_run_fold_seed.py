from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

import taxsyn_fl.pipeline as pipeline
from b36_config import load_b36_config
from run_fold_seed import run_fold_seed
from synth_release import STATES, YEARS, make_release, pooled_trainer
from taxsyn_fl.config import ReleaseExpect, RunConfig


def _write_config(path: Path, **updates) -> Path:
    raw = {
        "fold_seeds": [20260819, 20260820, 20260821, 20260822, 20260823],
        "training_seed": 20260819,
        "n_folds": 5,
        "method": "cf_fsd",
        "config": "configs/b1_state5_standard.yaml",
    }
    raw.update(updates)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    n_units = 1500
    tables = make_release(tmp_path_factory.mktemp("b36_release"), n_units=n_units)
    cfg = RunConfig(
        run_name="b36_test",
        tables=str(tables),
        folds=5,
        teacher_rounds=2,
        student_rounds=2,
        release=ReleaseExpect(
            release_id="release_synthetic_test",
            tax_units=n_units,
            rows=n_units * len(YEARS),
            states=STATES,
            years=YEARS,
        ),
        xgb_params={"nthread": 1},
    )
    return tables, cfg


def test_two_fold_seeds_end_to_end(synthetic, tmp_path, monkeypatch):
    tables, cfg = synthetic
    original_folds = pipeline.balanced_audit_folds
    monkeypatch.setattr(pipeline, "train_federated_job", pooled_trainer([]))
    outputs = []
    for fold_seed in (20260819, 20260820):
        out = tmp_path / f"fold_{fold_seed}"
        result = run_fold_seed(fold_seed, out, tables=tables, cfg=cfg)
        assert result["status"] == "PASS"
        assert pipeline.balanced_audit_folds is original_folds
        assert json.loads((out / "run_config.json").read_text())["seed"] == 20260819
        teachers = json.loads((out / "teachers.json").read_text())
        assert all(item["params"]["seed"] == 20260819 for item in teachers)
        pseudo = pd.read_parquet(out / "pseudo_targets.parquet")
        audited_folds = pseudo.loc[pseudo["audited"], "audit_fold"]
        assert set(audited_folds) == set(range(5))
        outputs.append((out, pseudo))

    first = outputs[0][1].loc[outputs[0][1]["audited"], "audit_fold"]
    second = outputs[1][1].loc[outputs[1][1]["audited"], "audit_fold"]
    assert not first.equals(second)
    for out, _ in outputs:
        assignment = json.loads((out / "fold_assignment.json").read_text())
        assert set(assignment["fold_counts"]) == {"0", "1", "2", "3", "4"}
        assert len(assignment["audit_fold_sha256"]) == 64
        assert (out / "validation_report.json").is_file()
        assert (out / "fold_record.json").is_file()


def test_config_loader_rules(tmp_path):
    loaded = load_b36_config(_write_config(tmp_path / "ok.yaml"))
    assert loaded.training_seed == 20260819
    assert loaded.config.is_absolute()
    cases = (
        ({"training_seed": 7}, "training_seed"),
        ({"fold_seeds": [20260819] * 5}, "distinct"),
        ({"fold_seeds": [1, 2, 3, 4, 5]}, "original seed"),
        ({"n_folds": 4}, "n_folds"),
    )
    for index, (updates, match) in enumerate(cases):
        with pytest.raises(ValueError, match=match):
            load_b36_config(_write_config(tmp_path / f"bad_{index}.yaml", **updates))


@pytest.mark.parametrize(
    "relative", ["b1_frozen/new", "b2_frozen/new", "kaggle_out/x", "phase_b2_outputs/x"]
)
def test_output_guard_refuses_frozen_looking_paths(tmp_path, relative):
    with pytest.raises(ValueError, match="refusing"):
        run_fold_seed(20260819, tmp_path / relative, validate=False)


def test_training_seed_must_remain_fixed(tmp_path):
    with pytest.raises(ValueError, match="training_seed"):
        run_fold_seed(20260819, tmp_path / "run", training_seed=20260820, validate=False)
