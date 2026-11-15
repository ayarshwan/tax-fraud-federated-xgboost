from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fold_validator import CHECK_NAMES, main, validate_folds
from taxsyn_fl.folds import balanced_audit_folds


SEED = 20260819
STATES = ["CA", "FL", "IL", "NY", "TX"]


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _build_run(root: Path, *, audited_rows: int = 30, fold_seed: int = SEED) -> Path:
    root.mkdir(parents=True)
    (root / "models").mkdir()
    rng = np.random.default_rng(881)
    n_unaudited = max(5, audited_rows // 5)
    n = audited_rows + n_unaudited
    states = np.asarray([STATES[index % 5] for index in range(n)])
    clients = states.copy()
    labels = np.asarray([(index % 7 == 0) or (index % 19 == 0) for index in range(audited_rows)], dtype=int)
    fold_source = pd.DataFrame({"client_id": clients[:audited_rows], "observed_positive_gap": labels})
    folds = balanced_audit_folds(
        fold_source, "client_id", "observed_positive_gap", n_folds=5, seed=fold_seed
    )
    teacher = rng.uniform(0.08, 0.92, size=(5, n))
    audited = np.arange(n) < audited_rows
    base = teacher.mean(axis=0)
    base[:audited_rows] = teacher[folds, np.arange(audited_rows)]
    propensity = np.full(audited_rows, 0.35)
    weights = 1 / propensity
    pseudo = np.clip(base, 0, 1)
    pseudo[:audited_rows] = np.clip(
        base[:audited_rows] + 0.05 * weights * (labels - base[:audited_rows]), 0, 1
    )
    pt = pd.DataFrame({
        "tax_unit_id": [f"T{index:06d}" for index in range(n)],
        "tax_year": [2019 + index % 4 for index in range(n)],
        "state": states,
        "client_id": clients,
        "audited": audited,
        "audit_fold": np.r_[folds, np.full(n_unaudited, -1)],
        "base_score": base,
        "observed_label": np.r_[labels.astype(float), np.full(n_unaudited, np.nan)],
        "propensity": np.r_[propensity, np.full(n_unaudited, np.nan)],
        "pseudo_target": pseudo,
    })
    pt.to_parquet(root / "pseudo_targets.parquet", index=False)
    scores = pt[["tax_unit_id", "tax_year"]].copy()
    for fold in range(5):
        scores[f"teacher_fold{fold}"] = teacher[fold].astype("float32")
    scores["base_score"] = base.astype("float32")
    scores.to_parquet(root / "teacher_scores.parquet", index=False)
    records = []
    for fold in range(5):
        training = pt.loc[pt["audited"] & (pt["audit_fold"] != fold)]
        client_record = {
            str(client): {
                "rows": int(len(group)),
                "positives": int(group["observed_label"].sum()),
                "negatives": int(len(group) - group["observed_label"].sum()),
            }
            for client, group in training.groupby("client_id")
        }
        records.append({
            "fold": fold,
            "clients": client_record,
            "training_audited_rows": int(len(training)),
            "held_out_audited_rows": int((folds == fold).sum()),
            "held_out_fold_excluded": fold,
            "params": {"seed": SEED},
            "seed": SEED,
            "sha256": f"fake-{fold}",
        })
        (root / "models" / f"teacher_fold{fold}.json").write_text("{}", encoding="utf-8")
    (root / "models" / "student.json").write_text("{}", encoding="utf-8")
    _write_json(root / "teachers.json", records)
    _write_json(root / "run_config.json", {
        "seed": SEED,
        "fold_seed": fold_seed,
        "folds": 5,
        "alpha": 0.05,
        "pseudo_clip_quantile": 0.975,
        "pseudo_normalize": False,
    })
    _write_json(root / "data_contract.json", {"operational_audits_train": audited_rows})
    _write_json(root / "run_manifest.json", {
        "config": {"seed": SEED},
        "student_job": {"params": {"seed": SEED}},
    })
    _write_json(root / "fold_record.json", {"fold_seed": fold_seed})
    return root


def _status(report: dict) -> dict[str, bool]:
    return {check["name"]: check["passed"] for check in report["checks"]}


def _validate(run: Path, expected: int = 30, reference: Path | None = None) -> dict:
    return validate_folds(
        run,
        expected_audited_rows=expected,
        fold_seed=SEED,
        n_folds=5,
        reference_run=reference,
    )


@pytest.fixture
def clean(tmp_path: Path) -> Path:
    return _build_run(tmp_path / "clean")


def test_clean_case_passes_all_checks_and_reports_composition(clean: Path) -> None:
    report = _validate(clean)
    assert report["passed"] is True
    assert [check["name"] for check in report["checks"]] == list(CHECK_NAMES)
    assert len(report["composition"]) == 5
    assert sum(row["audited_rows"] for row in report["composition"]) == 30
    assert report["positives_min"] <= report["positives_max"]
    assert all(set(STATES) <= set(row) for row in report["composition"])
    assert all({f"{state}_pos" for state in STATES} <= set(row) for row in report["composition"])


@pytest.mark.parametrize("mutation", ["duplicate", "missing"])
def test_duplicate_or_missing_audited_row_fails_checks_1_and_3(clean: Path, mutation: str) -> None:
    pt = pd.read_parquet(clean / "pseudo_targets.parquet")
    if mutation == "duplicate":
        pt = pd.concat([pt, pt.iloc[[0]]], ignore_index=True)
    else:
        pt = pt.drop(index=0).reset_index(drop=True)
    pt.to_parquet(clean / "pseudo_targets.parquet", index=False)
    status = _status(_validate(clean))
    assert status["audited_rows_complete"] is False
    assert status["no_row_in_multiple_folds_or_missing"] is False


def test_unaudited_row_with_fold_fails_check_2(clean: Path) -> None:
    pt = pd.read_parquet(clean / "pseudo_targets.parquet")
    pt.loc[~pt["audited"], "audit_fold"] = 0
    pt.to_parquet(clean / "pseudo_targets.parquet", index=False)
    assert _status(_validate(clean))["unaudited_have_no_fold"] is False


def test_label_swap_fails_recomputation_check_5(clean: Path) -> None:
    pt = pd.read_parquet(clean / "pseudo_targets.parquet")
    audited = pt.index[pt["audited"]].tolist()
    stored = pt.loc[audited, "audit_fold"].to_numpy()
    changed = False
    for left in audited:
        for right in audited:
            if pt.at[left, "observed_label"] == pt.at[right, "observed_label"]:
                continue
            candidate = pt.copy()
            candidate.loc[[left, right], "observed_label"] = candidate.loc[[right, left], "observed_label"].to_numpy()
            source = candidate.loc[candidate["audited"], ["client_id", "observed_label"]].rename(
                columns={"observed_label": "observed_positive_gap"}
            )
            recomputed = balanced_audit_folds(source, "client_id", "observed_positive_gap", 5, SEED)
            if not np.array_equal(recomputed, stored):
                pt = candidate
                changed = True
                break
        if changed:
            break
    assert changed, "synthetic fixture needs a discriminating label swap"
    pt.to_parquet(clean / "pseudo_targets.parquet", index=False)
    assert _status(_validate(clean))["balanced_logic_recomputed"] is False


def test_wrong_teacher_held_out_count_fails_check_7(clean: Path) -> None:
    teachers = json.loads((clean / "teachers.json").read_text(encoding="utf-8"))
    teachers[0]["held_out_audited_rows"] += 1
    _write_json(clean / "teachers.json", teachers)
    assert _status(_validate(clean))["teacher_never_trains_on_its_fold"] is False


def test_altered_pseudo_target_fails_check_8(clean: Path) -> None:
    pt = pd.read_parquet(clean / "pseudo_targets.parquet")
    pt.loc[0, "pseudo_target"] = min(1.0, float(pt.loc[0, "pseudo_target"]) + 0.02)
    pt.to_parquet(clean / "pseudo_targets.parquet", index=False)
    assert _status(_validate(clean))["oof_only_from_excluding_teacher"] is False


def test_changed_training_seed_fails_check_10(clean: Path) -> None:
    config = json.loads((clean / "run_config.json").read_text(encoding="utf-8"))
    config["seed"] = SEED + 1
    _write_json(clean / "run_config.json", config)
    assert _status(_validate(clean))["seed_separation_recorded"] is False


def test_membership_change_across_different_fold_seeds(tmp_path: Path) -> None:
    reference = _build_run(tmp_path / "reference", fold_seed=SEED + 1)
    current = _build_run(tmp_path / "current", fold_seed=SEED)
    report = _validate(current, reference=reference)
    check = next(item for item in report["checks"] if item["name"] == "membership_changes_across_seeds")
    assert check["passed"] is True
    assert "changed fraction=" in check["detail"]


def test_cli_exit_codes_and_refuses_output_inside_run(tmp_path: Path, capsys) -> None:
    clean = _build_run(tmp_path / "cli_clean", audited_rows=2360)
    output = tmp_path / "report.json"
    assert main(["--run-dir", str(clean), "--fold-seed", str(SEED), "--out", str(output)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 10 and all(line.startswith("PASS ") for line in lines)
    pt = pd.read_parquet(clean / "pseudo_targets.parquet")
    pt.loc[0, "pseudo_target"] = 0.123456
    pt.to_parquet(clean / "pseudo_targets.parquet", index=False)
    assert main(["--run-dir", str(clean), "--fold-seed", str(SEED), "--out", str(output)]) == 1
    with pytest.raises(SystemExit) as error:
        main([
            "--run-dir", str(clean),
            "--fold-seed", str(SEED),
            "--out", str(clean / "forbidden.json"),
        ])
    assert error.value.code == 2
