#!/usr/bin/env python3
"""Independently validate the artifacts of one completed CF-FSD run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

try:
    from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
    from taxsyn_fl.encoding import encode_frame, fit_category_maps
    from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
    from taxsyn_fl.history import add_causal_history
    from taxsyn_fl.manifest import sha256_file
    from taxsyn_fl.pseudo import corrected_pseudo_target
except ModuleNotFoundError:  # Allow ``python fl/tools/validate_outputs.py`` from the repo root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
    from taxsyn_fl.encoding import encode_frame, fit_category_maps
    from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
    from taxsyn_fl.history import add_causal_history
    from taxsyn_fl.manifest import sha256_file
    from taxsyn_fl.pseudo import corrected_pseudo_target


Check = Callable[[], str]


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _rounds(config: dict, manifest: dict, key: str) -> int:
    value = config.get(key)
    if value is None:
        value = manifest.get("config", {}).get(key)
    if value is None:
        raise AssertionError(f"missing {key} in run_config and manifest config")
    return int(value)


def _model_info(path: Path) -> tuple[str, int]:
    model = _read_json(path)
    if not isinstance(model, dict) or "learner" not in model:
        raise AssertionError(f"{path.name} is not an XGBoost model JSON")
    learner = model["learner"]
    objective = learner["objective"]["name"]
    booster = learner["gradient_booster"]
    tree_model = booster.get("model", booster)
    trees = tree_model.get("trees")
    if trees is not None:
        count = len(trees)
    else:
        count = int(tree_model["gbtree_model_param"]["num_trees"])
    return str(objective), count


def validate_run(run_dir: str | Path, tables_dir: str | Path) -> dict:
    """Run all post-hoc checks and return a JSON-serializable report."""
    run = Path(run_dir)
    tables = Path(tables_dir)
    checks: list[dict] = []

    def record(name: str, check: Check) -> None:
        try:
            detail = check()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001 - every failed audit check must be collected
            checks.append(
                {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
            )

    def artifacts_present() -> str:
        config = _read_json(run / "run_config.json")
        assert isinstance(config, dict)
        folds = int(config["folds"])
        required = [
            run / "models" / "student.json",
            run / "teacher_scores.parquet",
            run / "pseudo_targets.parquet",
            run / "test_predictions.parquet",
            run / "metrics.json",
            run / "teachers.json",
            run / "data_contract.json",
            run / "run_config.json",
            run / "run_manifest.json",
        ] + [run / "models" / f"teacher_fold{fold}.json" for fold in range(folds)]
        missing = [str(path.relative_to(run)) for path in required if not path.is_file()]
        if not (run / "logs").is_dir():
            missing.append("logs/")
        assert not missing, f"missing: {missing}"
        return f"all {len(required)} files and logs/ present"

    def manifest_checksums() -> str:
        manifest = _read_json(run / "run_manifest.json")
        assert isinstance(manifest, dict)
        artifacts = manifest["artifacts"]
        assert isinstance(artifacts, dict) and artifacts, "manifest artifacts is empty"
        bad = []
        for relpath, expected in artifacts.items():
            path = (run / relpath).resolve()
            assert path.is_relative_to(run.resolve()), f"artifact escapes run directory: {relpath}"
            if not path.is_file():
                bad.append(f"{relpath} missing")
                continue
            actual_hash = sha256_file(path)
            actual_bytes = path.stat().st_size
            if actual_hash != expected.get("sha256"):
                bad.append(f"{relpath} sha256")
            if actual_bytes != expected.get("bytes"):
                bad.append(f"{relpath} bytes")
        assert not bad, f"mismatches: {bad}"
        return f"verified {len(artifacts)} manifested artifacts"

    def row_alignment_and_ids() -> str:
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        scores = pd.read_parquet(run / "teacher_scores.parquet")
        key = ["tax_unit_id", "tax_year"]
        assert pseudo[key].equals(scores[key]), "artifact keys differ in value or order"
        assert not pseudo.duplicated(key).any(), "duplicate training keys"
        years = set(pd.to_numeric(pseudo["tax_year"]).astype(int).tolist())
        assert years == {2019, 2020, 2021, 2022}, f"training years are {sorted(years)}"
        panel = load_panel(tables)
        raw_train = panel.loc[prospective_masks(panel)["train"]]
        artifact_keys = set(map(tuple, pseudo[key].itertuples(index=False, name=None)))
        raw_keys = set(map(tuple, raw_train[key].itertuples(index=False, name=None)))
        assert artifact_keys == raw_keys, "artifact keys do not equal raw-panel train keys"
        return f"{len(pseudo)} unique aligned train rows"

    def audit_set_recomputed() -> str:
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        panel = load_panel(tables)
        train = panel.loc[prospective_masks(panel)["train"]].copy()
        keyed = train.set_index(["tax_unit_id", "tax_year"])
        assert keyed.index.is_unique, "duplicate raw-panel training keys"
        keys = pd.MultiIndex.from_frame(pseudo[["tax_unit_id", "tax_year"]])
        aligned = keyed.reindex(keys)
        assert not aligned.isna().all(axis=1).any(), "training key missing from raw panel"
        expected = operational_audit_mask(aligned).to_numpy(bool)
        actual = pseudo["audited"].to_numpy(bool)
        assert np.array_equal(actual, expected), (
            "stored audited flags differ from raw operational set"
        )
        channel = aligned["selection_channel"].fillna("").astype(str).str.lower()
        research = channel.str.contains("research|random").to_numpy()
        assert not actual[research].any(), "research/random-channel row marked audited"
        return (
            f"{int(expected.sum())} operational audits; "
            f"{int(research.sum())} research/random rows"
        )

    def oof_rule() -> str:
        config = _read_json(run / "run_config.json")
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        scores = pd.read_parquet(run / "teacher_scores.parquet")
        folds = int(config["folds"])
        columns = [f"teacher_fold{fold}" for fold in range(folds)]
        assert set(columns) <= set(scores.columns), "teacher score columns missing"
        audited = pseudo["audited"].to_numpy(bool)
        fold_ids = pseudo["audit_fold"].to_numpy()
        assert np.all((fold_ids[audited] >= 0) & (fold_ids[audited] < folds)), "invalid audit fold"
        assert np.all(fold_ids[~audited] == -1), "unaudited row has an audit fold"
        positions = np.flatnonzero(audited)
        legal = np.array(
            [scores[f"teacher_fold{int(fold_ids[i])}"].iloc[i] for i in positions], dtype=float
        )
        base = pseudo["base_score"].to_numpy(float)
        assert np.allclose(base[audited], legal, atol=1e-6, rtol=0), "audited OOF score mismatch"
        mean_score = scores[columns].mean(axis=1).to_numpy(float)
        assert np.allclose(
            base[~audited], mean_score[~audited], atol=1e-5, rtol=0
        ), "unaudited teacher-mean score mismatch"
        return f"OOF rule verified for {int(audited.sum())} audited rows"

    def teacher_did_not_train_on_own_fold() -> str:
        config = _read_json(run / "run_config.json")
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        records = _read_json(run / "teachers.json")
        folds = int(config["folds"])
        assert isinstance(records, list) and len(records) == folds, "teacher record count mismatch"
        audited = pseudo["audited"].to_numpy(bool)
        fold_ids = pseudo["audit_fold"].to_numpy()
        total = int(audited.sum())
        seen = set()
        for record_item in records:
            fold = int(record_item["fold"])
            assert fold not in seen and 0 <= fold < folds, f"invalid/duplicate teacher fold {fold}"
            seen.add(fold)
            assert int(record_item["held_out_fold_excluded"]) == fold
            held = int(((fold_ids == fold) & audited).sum())
            assert int(record_item["held_out_audited_rows"]) == held
            assert int(record_item["training_audited_rows"]) + held == total
        assert seen == set(range(folds)), "teacher folds are incomplete"
        return f"all {folds} teachers exclude their own fold; total audits {total}"

    def pseudo_target_recomputed() -> str:
        config = _read_json(run / "run_config.json")
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        audited = pseudo["audited"].to_numpy(bool)
        base = pseudo["base_score"].to_numpy(float)
        observed = pseudo["observed_label"].fillna(0).to_numpy(float)
        propensity = pseudo["propensity"].fillna(0).to_numpy(float)
        expected = corrected_pseudo_target(
            base,
            audited,
            observed,
            propensity,
            alpha=float(config["alpha"]),
            clip_q=float(config["pseudo_clip_quantile"]),
            normalize=bool(config["pseudo_normalize"]),
        )
        actual = pseudo["pseudo_target"].to_numpy(float)
        assert np.allclose(actual, expected, atol=1e-9, rtol=0), (
            "pseudo-target recomputation mismatch"
        )
        assert np.allclose(
            actual[~audited], np.clip(base[~audited], 0, 1), atol=1e-9, rtol=0
        ), "unaudited pseudo-target differs from clipped base score"
        return f"recomputed {len(actual)} pseudo-targets"

    def pseudo_target_bounds() -> str:
        values = pd.read_parquet(run / "pseudo_targets.parquet", columns=["pseudo_target"])[
            "pseudo_target"
        ].to_numpy(float)
        assert np.isfinite(values).all(), "non-finite pseudo-target"
        assert ((values >= 0) & (values <= 1)).all(), "pseudo-target outside [0, 1]"
        return f"{len(values)} finite values in [0, 1]"

    def propensity_valid() -> str:
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        audited = pseudo["audited"].to_numpy(bool)
        propensity = pseudo["propensity"].to_numpy(float)
        observed = pseudo["observed_label"].to_numpy(float)
        assert np.isfinite(propensity[audited]).all(), "audited propensity is non-finite"
        assert ((propensity[audited] > 0) & (propensity[audited] <= 1)).all(), "bad propensity"
        assert np.isin(observed[audited], [0.0, 1.0]).all(), "audited label is not binary"
        assert np.isnan(propensity[~audited]).all(), "propensity leaks into unaudited rows"
        assert np.isnan(observed[~audited]).all(), "observed label leaks into unaudited rows"
        return "audited fields valid and unaudited label fields empty"

    def no_latent_in_training_features() -> str:
        config = _read_json(run / "run_config.json")
        contract = _read_json(run / "data_contract.json")
        feature_count = config.get("feature_count", contract.get("feature_count"))
        assert feature_count is not None and int(feature_count) > 0, "feature_count missing"
        derived = (
            list(FULL54)
            + [f"{name}__lag1" for name in FULL54]
            + [f"{name}__delta1" for name in MONETARY_FOR_DELTAS if name in FULL54]
            + ["history_length"]
        )
        validate_predictors(derived)
        assert int(feature_count) == len(derived), (
            f"feature_count {feature_count} does not match derived count {len(derived)}"
        )
        bad = []
        for filename in ("pseudo_targets.parquet", "teacher_scores.parquet"):
            columns = pd.read_parquet(run / filename).columns
            bad.extend(
                f"{filename}:{column}"
                for column in columns
                if "latent" in column.lower() or "true_tax_gap" in column.lower()
            )
        assert not bad, f"forbidden training-artifact columns: {bad}"
        return f"{feature_count} predictors validated; no latent columns"

    def student_artifact() -> str:
        config = _read_json(run / "run_config.json")
        manifest = _read_json(run / "run_manifest.json")
        folds = int(config["folds"])
        student_rounds = _rounds(config, manifest, "student_rounds")
        teacher_rounds = _rounds(config, manifest, "teacher_rounds")
        objective, trees = _model_info(run / "models" / "student.json")
        assert objective == "reg:squarederror", f"student objective is {objective}"
        assert trees == student_rounds, f"student trees {trees} != rounds {student_rounds}"
        for fold in range(folds):
            objective, trees = _model_info(run / "models" / f"teacher_fold{fold}.json")
            assert objective == "binary:logistic", f"teacher {fold} objective is {objective}"
            assert trees == teacher_rounds, (
                f"teacher {fold} trees {trees} != rounds {teacher_rounds}"
            )
        return f"student and {folds} teacher model JSON files validated"

    def prediction_file_sane() -> str:
        predictions = pd.read_parquet(run / "test_predictions.parquet")
        required = {
            "tax_unit_id",
            "tax_year",
            "state",
            "client_id",
            "latent_positive_gap",
            "true_tax_gap_amount",
            "panel_weight",
            "score",
        }
        assert required <= set(predictions.columns), (
            f"missing columns: {sorted(required - set(predictions))}"
        )
        scores = predictions["score"].to_numpy(float)
        assert np.isfinite(scores).all(), "non-finite prediction score"
        years = set(pd.to_numeric(predictions["tax_year"]).astype(int).tolist())
        assert years <= {2024, 2025} and years, f"test years are {sorted(years)}"
        panel = load_panel(tables)
        raw_states = set(panel["state"].astype(str))
        predicted_states = set(predictions["state"].astype(str))
        assert len(raw_states) == 5, f"raw panel has {len(raw_states)} states"
        assert predicted_states == raw_states, "prediction states differ from raw panel states"
        expected = average_precision_score(
            predictions["latent_positive_gap"],
            scores,
            sample_weight=predictions["panel_weight"],
        )
        metrics = _read_json(run / "metrics.json")
        actual = float(metrics["test_latent"]["auprc"])
        assert np.isclose(actual, expected, atol=1e-9, rtol=0), (
            f"AUPRC {actual} != recomputed {expected}"
        )
        return f"{len(predictions)} test predictions; AUPRC {expected:.9f}"

    def models_reproduce_scores() -> str:
        config = _read_json(run / "run_config.json")
        folds = int(config["folds"])
        panel = load_panel(tables)
        panel, columns = add_causal_history(panel, FULL54, MONETARY_FOR_DELTAS)
        masks = prospective_masks(panel)
        train = panel.loc[masks["train"]].copy()
        test = panel.loc[masks["test"]].copy()
        category_maps = fit_category_maps(train, columns)
        x_train, _ = encode_frame(train, columns, category_maps)
        x_test, _ = encode_frame(test, columns, category_maps)
        x_train = np.asarray(x_train, dtype=np.float32)
        x_test = np.asarray(x_test, dtype=np.float32)

        key = ["tax_unit_id", "tax_year"]
        pseudo = pd.read_parquet(run / "pseudo_targets.parquet")
        teacher_scores = pd.read_parquet(run / "teacher_scores.parquet")
        assert train[key].reset_index(drop=True).equals(pseudo[key].reset_index(drop=True)), (
            "reconstructed training keys differ from pseudo_targets order"
        )
        assert pseudo[key].equals(teacher_scores[key]), (
            "teacher_scores keys differ from pseudo_targets order"
        )
        teacher_dmatrix = xgb.DMatrix(x_train)
        teacher_diffs = []
        for fold in range(folds):
            column = f"teacher_fold{fold}"
            predicted = xgb.Booster(
                model_file=str(run / "models" / f"teacher_fold{fold}.json")
            ).predict(teacher_dmatrix)
            expected = teacher_scores[column].to_numpy(float)
            max_diff = float(np.max(np.abs(predicted - expected)))
            teacher_diffs.append(max_diff)
            assert np.allclose(predicted, expected, atol=1e-5, rtol=0), (
                f"{column} model/score mismatch; max abs diff {max_diff:.9g}"
            )

        test_predictions = pd.read_parquet(run / "test_predictions.parquet")
        assert test[key].reset_index(drop=True).equals(
            test_predictions[key].reset_index(drop=True)
        ), "reconstructed test keys differ from test_predictions order"
        student_predicted = xgb.Booster(
            model_file=str(run / "models" / "student.json")
        ).predict(xgb.DMatrix(x_test))
        student_expected = test_predictions["score"].to_numpy(float)
        student_diff = float(np.max(np.abs(student_predicted - student_expected)))
        assert np.allclose(student_predicted, student_expected, atol=1e-5, rtol=0), (
            f"student model/score mismatch; max abs diff {student_diff:.9g}"
        )
        return (
            "max abs diffs: teachers "
            + ", ".join(f"fold{fold}={diff:.9g}" for fold, diff in enumerate(teacher_diffs))
            + f"; student={student_diff:.9g}"
        )

    named_checks: list[tuple[str, Check]] = [
        ("artifacts_present", artifacts_present),
        ("manifest_checksums", manifest_checksums),
        ("row_alignment_and_ids", row_alignment_and_ids),
        ("audit_set_recomputed", audit_set_recomputed),
        ("oof_rule", oof_rule),
        ("teacher_did_not_train_on_own_fold", teacher_did_not_train_on_own_fold),
        ("pseudo_target_recomputed", pseudo_target_recomputed),
        ("pseudo_target_bounds", pseudo_target_bounds),
        ("propensity_valid", propensity_valid),
        ("no_latent_in_training_features", no_latent_in_training_features),
        ("student_artifact", student_artifact),
        ("prediction_file_sane", prediction_file_sane),
        ("models_reproduce_scores", models_reproduce_scores),
    ]
    for name, check in named_checks:
        record(name, check)
    return {"passed": all(item["passed"] for item in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    """Validate CLI arguments, write the report, and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--tables", required=True)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = validate_run(args.run_dir, args.tables)
    out = Path(args.out) if args.out else Path(args.run_dir) / "validation_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status} {check['name']}: {check['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
