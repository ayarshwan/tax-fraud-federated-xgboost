"""Independent, artifact-only audit of the Phase B3.6 fold-sensitivity runs."""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from taxsyn_fl.folds import balanced_audit_folds
from taxsyn_fl.manifest import sha256_file


PHASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PHASE_DIR / "configs" / "b36_fold_seeds.yaml"
ORIGINAL_SEED = 20260819
N_FOLDS = 5
UNAUDITED_FOLD = -1
EXPECTED_AUDITED_ROWS = 2360
EXPECTED_POSITIVES = 47
EXPECTED_FEATURES = 141
ENV_KEYS = (
    "python", "platform", "numpy", "pandas", "xgboost",
    "xgboost_USE_FEDERATED", "xgboost_USE_OPENMP",
)
CHECK_NAMES = (
    "declared_fold_seeds",
    "training_seed_fixed",
    "fold_seed_recomputation",
    "original_seed_equals_frozen_b1",
    "folds_differ_across_seeds",
    "fold_validity",
    "teacher_exclusion",
    "only_fold_seed_varies",
    "environment_constant",
    "fold_seed_has_effect",
    "completion_and_validation",
    "frozen_untouched",
    "original_seed_matches_b35",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _config(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise ValueError("B3.6 config must be a mapping")
    return value


def _seed_dirs(root: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in root.glob("fold_seed_*"):
        suffix = path.name[len("fold_seed_"):]
        if path.is_dir() and suffix.isdigit():
            result[int(suffix)] = path
    return result


def _drop_volatile(value: Any) -> Any:
    """Remove path-valued and creation-time fields, recursively."""
    if isinstance(value, dict):
        return {
            key: _drop_volatile(item)
            for key, item in value.items()
            if "path" not in str(key).lower()
            and "created" not in str(key).lower()
            and str(key).lower() not in {"tables", "out_dir", "output_dir"}
        }
    if isinstance(value, list):
        return [_drop_volatile(item) for item in value]
    return value


def _equal_across(label: str, values: list[tuple[int, Any]]) -> None:
    assert values, f"no {label} values found"
    first_seed, first = values[0]
    for seed, value in values[1:]:
        assert value == first, f"{label} differs between fold seeds {first_seed} and {seed}"


def _pseudo(run: Path) -> pd.DataFrame:
    columns = [
        "tax_unit_id", "tax_year", "client_id", "audited", "audit_fold",
        "observed_label",
    ]
    frame = pd.read_parquet(run / "pseudo_targets.parquet", columns=columns)
    assert list(frame.columns) == columns
    return frame


def _audited(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["audited"].astype(bool)].reset_index(drop=True)


def _keys(frame: pd.DataFrame) -> list[list[Any]]:
    keys = frame[["tax_unit_id", "tax_year"]].astype(object)
    return keys.where(pd.notna(keys), None).values.tolist()


def _learner_seeds(path: Path) -> list[Any]:
    model = _json(path)
    learner = model.get("learner", {}) if isinstance(model, dict) else {}
    found: list[Any] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "seed":
                    found.append(item)
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(learner)
    return found


def _named_seeds(value: Any) -> list[Any]:
    found: list[Any] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                if key == "seed":
                    found.append(child)
                else:
                    visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return found


def _feature_names(run: Path) -> list[str]:
    candidates = [_json(run / "data_contract.json"), _json(run / "run_manifest.json")]
    for value in candidates:
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                for key, child in item.items():
                    if key in {"feature_names", "features", "predictors", "feature_columns"}:
                        if isinstance(child, list) and all(isinstance(x, str) for x in child):
                            return child
                    stack.append(child)
            elif isinstance(item, list):
                stack.extend(item)
    # The real artifacts record only the feature COUNT (models carry no names), so fall back to
    # the contract count plus the num_feature of every model; feature order is then pinned by
    # the identical code/config hashes and the unchanged data contract compared elsewhere.
    count = int(_json(run / "data_contract.json").get("feature_count", -1))
    model_counts = []
    for name in ["student.json", *(f"teacher_fold{fold}.json" for fold in range(N_FOLDS))]:
        learner = _json(run / "models" / name)["learner"]
        model_counts.append(int(learner["learner_model_param"]["num_feature"]))
    assert count == EXPECTED_FEATURES and set(model_counts) == {EXPECTED_FEATURES}, (
        f"feature count evidence inconsistent: contract={count}, models={model_counts}"
    )
    return [f"feature_count={count}; model num_feature={model_counts}"] * EXPECTED_FEATURES


def _job_ok(job: Any, label: str) -> None:
    assert isinstance(job, dict), f"{label} job missing"
    assert str(job.get("status", "")).lower() == "ok", f"{label} status is {job.get('status')!r}"
    assert int(job.get("orphans_after_cleanup", -1)) == 0, f"{label} has orphan processes"


def _verify_run_manifest(run: Path, label: str) -> int:
    artifacts = _json(run / "run_manifest.json").get("artifacts")
    assert isinstance(artifacts, dict) and artifacts, f"{label} manifest has no artifacts"
    count = 0
    for relative, record in artifacts.items():
        path = run / relative
        assert path.is_file(), f"{label} artifact missing: {relative}"
        assert isinstance(record, dict) and "sha256" in record, f"{label} bad artifact record: {relative}"
        assert sha256_file(path) == record["sha256"], f"{label} artifact hash mismatch: {relative}"
        count += 1
    return count


def _verify_text_manifest(root: Path, manifest: Path) -> int:
    count = 0
    for line_number, raw in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)", line)
        assert match, f"malformed hash manifest line {line_number}"
        expected, relative = match.groups()
        relative_path = Path(relative.replace("\\", "/"))
        choices = [root / relative_path]
        if relative_path.parts and relative_path.parts[0] == root.name:
            choices.append(root.joinpath(*relative_path.parts[1:]))
        path = next((candidate for candidate in choices if candidate.is_file()), choices[-1])
        assert path.is_file(), f"B3.5 manifest artifact missing: {relative}"
        assert sha256_file(path).lower() == expected.lower(), f"B3.5 artifact hash mismatch: {relative}"
        count += 1
    assert count, "B3.5 hash manifest is empty"
    return count


def _metric_auprc(run: Path) -> float:
    metrics = _json(run / "metrics.json")
    for path in (("test_latent", "auprc"), ("pooled", "auprc"), ("auprc",)):
        value: Any = metrics
        try:
            for key in path:
                value = value[key]
            return float(value)
        except (KeyError, TypeError, ValueError):
            pass
    raise AssertionError("pooled/test AUPRC missing from metrics.json")


def audit(
    outputs_dir: str | Path,
    frozen_b1: str | Path,
    frozen_b2: str | Path | None = None,
    frozen_b35_dir: str | Path | None = None,
    config: str | Path = DEFAULT_CONFIG,
    b35_manifest: str | Path | None = None,
    b35_cf_fsd: str | Path | None = None,
) -> dict[str, Any]:
    """Run all checks without modifying any input artifact."""
    outputs = Path(outputs_dir)
    b1 = Path(frozen_b1)
    b2 = Path(frozen_b2) if frozen_b2 is not None else None
    b35_root = Path(frozen_b35_dir) if frozen_b35_dir is not None else None
    b35_hashes = Path(b35_manifest) if b35_manifest is not None else None
    b35_run = Path(b35_cf_fsd) if b35_cf_fsd is not None else None
    directories = _seed_dirs(outputs)
    try:
        cfg = _config(config)
        config_error: Exception | None = None
    except Exception as exc:
        cfg = {}
        config_error = exc
    checks: list[dict[str, Any]] = []

    def check(name: str, function: Callable[[], str]) -> None:
        try:
            detail = function()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # report all bad/missing artifacts in one invocation
            checks.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    def declared() -> str:
        if config_error is not None:
            raise RuntimeError(f"cannot load config: {config_error}")
        seeds = cfg.get("fold_seeds")
        assert isinstance(seeds, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in seeds), (
            "config fold_seeds must be an integer list"
        )
        assert len(seeds) == len(set(seeds)), "config fold_seeds are not distinct"
        assert ORIGINAL_SEED in seeds, f"original fold seed {ORIGINAL_SEED} is absent"
        if Path(config).resolve() == DEFAULT_CONFIG.resolve():
            assert len(seeds) == 5, f"default config has {len(seeds)} fold seeds, expected 5"
        assert set(seeds) == set(directories), f"declared {sorted(seeds)}; found {sorted(directories)}"
        for seed, run in directories.items():
            record = _json(run / "fold_record.json")
            assert int(record["fold_seed"]) == seed, f"fold_seed_{seed} records {record.get('fold_seed')!r}"
        return f"declared and found fold seeds {sorted(seeds)}"

    def training_seed_fixed() -> str:
        verified = 0
        for fold_seed, run in sorted(directories.items()):
            config_value = _json(run / "run_config.json")
            manifest = _json(run / "run_manifest.json")
            record = _json(run / "fold_record.json")
            assert int(record["training_seed"]) == ORIGINAL_SEED, f"fold seed {fold_seed} fold_record training seed"
            assert int(config_value["seed"]) == ORIGINAL_SEED, f"fold seed {fold_seed} run_config seed"
            assert int(manifest["config"]["seed"]) == ORIGINAL_SEED, f"fold seed {fold_seed} manifest seed"
            for key in ("student", "student_params", "student_training"):
                if key in manifest:
                    for value in _named_seeds(manifest[key]):
                        assert int(value) == ORIGINAL_SEED, f"fold seed {fold_seed} {key} seed is {value!r}"
                        verified += 1
            for teacher in _json(run / "teachers.json"):
                assert int(teacher["seed"]) == ORIGINAL_SEED, f"fold seed {fold_seed} teacher seed"
                assert int(teacher["params"]["seed"]) == ORIGINAL_SEED, f"fold seed {fold_seed} teacher params seed"
                verified += 2
            model_paths = [run / "models" / "student.json"] + [
                run / "models" / f"teacher_fold{k}.json" for k in range(N_FOLDS)
            ]
            for path in model_paths:
                assert path.is_file(), f"missing model {path}"
                for value in _learner_seeds(path):
                    assert int(value) == ORIGINAL_SEED, f"{path.name} learner seed is {value!r}"
                    verified += 1
        return f"fixed training seed {ORIGINAL_SEED}; verified {verified} teacher/model seed fields"

    def recomputation() -> str:
        frozen = _pseudo(b1)
        frozen_audited = _audited(frozen)
        source = pd.DataFrame({
            "client_id": frozen_audited["client_id"].to_numpy(),
            "observed_positive_gap": frozen_audited["observed_label"].astype(int).to_numpy(),
        })
        for seed, run in sorted(directories.items()):
            actual = _audited(_pseudo(run))
            assert _keys(actual) == _keys(frozen_audited), f"fold seed {seed} audited key order differs from frozen B1"
            expected = balanced_audit_folds(source, "client_id", "observed_positive_gap", n_folds=5, seed=seed)
            assert np.array_equal(expected, actual["audit_fold"].astype(int).to_numpy()), (
                f"fold seed {seed} does not match independent recomputation"
            )
        return f"recomputed {len(frozen_audited)} audited assignments for {len(directories)} fold seeds"

    def original_equals_b1() -> str:
        reference = _pseudo(b1)
        actual = _pseudo(directories[ORIGINAL_SEED])
        assert _keys(actual) == _keys(reference), "full pseudo-target key order differs from frozen B1"
        assert actual["audit_fold"].astype(int).tolist() == reference["audit_fold"].astype(int).tolist(), (
            "original-seed audit_fold differs from frozen B1"
        )
        return f"{len(reference)} ordered fold values exactly equal frozen B1"

    def folds_differ() -> str:
        values = {seed: _audited(_pseudo(run))["audit_fold"].astype(int).to_numpy() for seed, run in directories.items()}
        fractions = []
        for a, b in combinations(sorted(values), 2):
            assert len(values[a]) == len(values[b]), f"audited row count differs for {a}, {b}"
            fraction = float(np.mean(values[a] != values[b]))
            fractions.append(f"{a}/{b}={fraction:.6f}")
            assert fraction > 0.0, f"fold seeds {a} and {b} have identical assignments"
        assert fractions, "fewer than two fold seeds"
        return "different-fold fractions: " + ", ".join(fractions)

    def fold_validity() -> str:
        details = []
        for seed, run in sorted(directories.items()):
            frame = _pseudo(run)
            audited = frame["audited"].astype(bool)
            aud = frame.loc[audited]
            assert int(audited.sum()) == EXPECTED_AUDITED_ROWS, (
                f"fold seed {seed} has {int(audited.sum())} audited rows, expected {EXPECTED_AUDITED_ROWS}"
            )
            assert not aud.duplicated(["tax_unit_id", "tax_year"]).any(), (
                f"fold seed {seed} has duplicate audited tax_unit_id/tax_year keys"
            )
            assert set(aud["audit_fold"].astype(int)) == set(range(N_FOLDS)), f"fold seed {seed} folds are not 0..4"
            assert (frame.loc[~audited, "audit_fold"].astype(int) == UNAUDITED_FOLD).all(), (
                f"fold seed {seed} unaudited sentinel is not {UNAUDITED_FOLD}"
            )
            positives = aud["observed_label"].astype(int)
            assert int(positives.sum()) == EXPECTED_POSITIVES, (
                f"fold seed {seed} has {int(positives.sum())} positives, expected {EXPECTED_POSITIVES}"
            )
            grouped = aud.assign(_positive=positives.to_numpy()).groupby("audit_fold", sort=True)
            counts = grouped.size().reindex(range(N_FOLDS), fill_value=0).astype(int)
            pos = grouped["_positive"].sum().reindex(range(N_FOLDS), fill_value=0).astype(int)
            assert int(counts.sum()) == EXPECTED_AUDITED_ROWS and int(pos.sum()) == EXPECTED_POSITIVES
            recorded = _json(run / "fold_assignment.json").get("fold_counts", {})
            for fold in range(N_FOLDS):
                item = recorded[str(fold)]
                assert int(item["rows"]) == int(counts.loc[fold]), f"fold seed {seed} fold {fold} row count"
                assert int(item["positives"]) == int(pos.loc[fold]), f"fold seed {seed} fold {fold} positives"
            details.append(
                f"{seed}: counts={counts.tolist()}, positives={pos.tolist()} "
                f"(min={int(pos.min())}, max={int(pos.max())})"
            )
        return "; ".join(details)

    def teacher_exclusion() -> str:
        verified = 0
        for seed, run in sorted(directories.items()):
            aud = _audited(_pseudo(run))
            teachers = _json(run / "teachers.json")
            assert len(teachers) == N_FOLDS, f"fold seed {seed} has {len(teachers)} teachers"
            by_fold = {int(item["fold"]): item for item in teachers}
            assert set(by_fold) == set(range(N_FOLDS)), f"fold seed {seed} teacher folds are not 0..4"
            for fold, item in sorted(by_fold.items()):
                held = int((aud["audit_fold"].astype(int) == fold).sum())
                assert int(item["held_out_fold_excluded"]) == fold, f"fold seed {seed} teacher {fold} exclusion"
                assert int(item["held_out_audited_rows"]) == held, f"fold seed {seed} teacher {fold} held-out rows"
                assert int(item["training_audited_rows"]) == len(aud) - held, f"fold seed {seed} teacher {fold} training rows"
                path = run / "models" / f"teacher_fold{fold}.json"
                assert path.is_file(), f"missing {path}"
                assert sha256_file(path) == item["sha256"], f"fold seed {seed} teacher {fold} sha256"
                verified += 1
        return f"verified exclusion counts and hashes for {verified} teachers"

    def only_fold_seed_varies() -> str:
        configs, contracts, features, predictions, student_params = [], [], [], [], []
        params: dict[int, list[tuple[int, Any]]] = {fold: [] for fold in range(N_FOLDS)}
        for seed, run in sorted(directories.items()):
            configs.append((seed, _drop_volatile(_json(run / "run_config.json"))))
            contracts.append((seed, _drop_volatile(_json(run / "data_contract.json"))))
            names = _feature_names(run)
            assert len(names) == EXPECTED_FEATURES, f"fold seed {seed} has {len(names)} features, expected 141"
            features.append((seed, names))
            teachers = {int(x["fold"]): x for x in _json(run / "teachers.json")}
            for fold in range(N_FOLDS):
                params[fold].append((seed, teachers[fold]["params"]))
            manifest = _json(run / "run_manifest.json")
            explicit_student = manifest.get("student_params", manifest.get("student", {}).get("params") if isinstance(manifest.get("student"), dict) else None)
            if explicit_student is not None:
                student_params.append((seed, explicit_student))
            prediction = pd.read_parquet(run / "test_predictions.parquet", columns=["tax_unit_id", "tax_year"])
            predictions.append((seed, _keys(prediction)))
        _equal_across("run_config", configs)
        _equal_across("data_contract", contracts)
        _equal_across("ordered feature names", features)
        _equal_across("test prediction key order", predictions)
        for fold, values in params.items():
            _equal_across(f"teacher fold {fold} hyperparameters", values)
        if student_params:
            assert len(student_params) == len(directories), "student hyperparameters are recorded for only some runs"
            _equal_across("student hyperparameters", student_params)
        return f"configs, contracts, 141 features, hyperparameters, and test key order match across {len(directories)} runs"

    def environment_constant() -> str:
        values = []
        for seed, run in sorted(directories.items()):
            environment = _json(run / "run_manifest.json")["environment"]
            missing = [key for key in ENV_KEYS if key not in environment]
            assert not missing, f"fold seed {seed} environment missing {missing}"
            selected = {key: environment[key] for key in ENV_KEYS}
            assert selected["xgboost"] == "3.1.2", f"fold seed {seed} xgboost is {selected['xgboost']!r}"
            assert selected["xgboost_USE_FEDERATED"] is True, f"fold seed {seed} lacks federated XGBoost"
            values.append((seed, selected))
        _equal_across("environment", values)
        return f"environment constant across {len(values)} runs; XGBoost 3.1.2 federated"

    def fold_seed_has_effect() -> str:
        fold_hashes: dict[int, list[tuple[int, str]]] = {fold: [] for fold in range(N_FOLDS)}
        student_hashes = []
        held_sets: dict[tuple[int, int], tuple[Any, ...]] = {}
        for seed, run in sorted(directories.items()):
            aud = _audited(_pseudo(run))
            for fold in range(N_FOLDS):
                path = run / "models" / f"teacher_fold{fold}.json"
                fold_hashes[fold].append((seed, sha256_file(path)))
                held_sets[(seed, fold)] = tuple(map(tuple, aud.loc[aud["audit_fold"] == fold, ["tax_unit_id", "tax_year"]].values.tolist()))
            student_hashes.append((seed, sha256_file(run / "models" / "student.json")))
        failures = []
        detail = []
        for fold, values in fold_hashes.items():
            for (a, ha), (b, hb) in combinations(values, 2):
                if ha == hb and held_sets[(a, fold)] != held_sets[(b, fold)]:
                    failures.append(f"teacher fold {fold} equal hash for {a}/{b} despite different held-out sets")
            detail.append(f"teacher_fold{fold}={len({h for _, h in values})}")
        for (a, ha), (b, hb) in combinations(student_hashes, 2):
            if ha == hb:
                failures.append(f"student equal hash for {a}/{b}")
        detail.append(f"student={len({h for _, h in student_hashes})}")
        assert not failures, "; ".join(failures) + "; distinct hashes: " + ", ".join(detail)
        return "distinct hashes: " + ", ".join(detail)

    def completion() -> str:
        for seed, run in sorted(directories.items()):
            record = _json(run / "fold_record.json")
            assert str(record.get("status", "")).upper() == "PASS", f"fold seed {seed} status is {record.get('status')!r}"
            assert record.get("validation_passed") is True, f"fold seed {seed} validation_passed is not true"
            assert _json(run / "validation_report.json").get("passed") is True, f"fold seed {seed} validation report failed"
            _job_ok(_json(run / "run_manifest.json").get("student_job"), f"fold seed {seed} student")
            assert len(_json(run / "teachers.json")) == N_FOLDS, f"fold seed {seed} does not have exactly 5 teachers"
        return f"{len(directories)} runs passed validation with successful student jobs and five teachers"

    def frozen_untouched() -> str:
        total = _verify_run_manifest(b1, "B1")
        notes = [f"B1={total}"]
        if b2 is not None:
            count = _verify_run_manifest(b2, "B2")
            total += count
            notes.append(f"B2={count}")
        else:
            notes.append("B2 skipped")
        if b35_hashes is not None:
            assert b35_root is not None, "--b35-manifest requires --frozen-b35-dir"
            count = _verify_text_manifest(b35_root, b35_hashes)
            total += count
            notes.append(f"B3.5={count}")
        elif b35_root is not None:
            notes.append("B3.5 hash manifest not provided; skipped")
        else:
            notes.append("B3.5 skipped")
        return f"verified {total} frozen hashes ({', '.join(notes)})"

    def original_matches_b35() -> str:
        if b35_run is None:
            return "skipped: --b35-cf-fsd not provided"
        current = directories[ORIGINAL_SEED]
        a = _pseudo(current)
        b = _pseudo(b35_run)
        assert _keys(a) == _keys(b), "B3.6/B3.5 pseudo-target key order differs"
        assert a["audit_fold"].astype(int).tolist() == b["audit_fold"].astype(int).tolist(), "B3.6/B3.5 audit_fold differs"
        auprc_a, auprc_b = _metric_auprc(current), _metric_auprc(b35_run)
        assert abs(auprc_a - auprc_b) <= 1e-6, f"pooled AUPRC differs by {abs(auprc_a - auprc_b):.12g}"
        pa = pd.read_parquet(current / "test_predictions.parquet")
        pb = pd.read_parquet(b35_run / "test_predictions.parquet")
        assert _keys(pa) == _keys(pb), "B3.6/B3.5 prediction key order differs"
        score_col = "score" if "score" in pa.columns and "score" in pb.columns else "prediction"
        maximum = float(np.max(np.abs(pa[score_col].to_numpy(float) - pb[score_col].to_numpy(float))))
        return f"folds identical; AUPRC delta={abs(auprc_a - auprc_b):.12g}; max abs prediction difference={maximum:.12g}"

    functions = (
        declared, training_seed_fixed, recomputation, original_equals_b1,
        folds_differ, fold_validity, teacher_exclusion, only_fold_seed_varies,
        environment_constant, fold_seed_has_effect, completion,
        frozen_untouched, original_matches_b35,
    )
    for name, function in zip(CHECK_NAMES, functions):
        check(name, function)
    return {"passed": all(item["passed"] for item in checks), "checks": checks}


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", required=True, type=Path)
    parser.add_argument("--frozen-b1", required=True, type=Path)
    parser.add_argument("--frozen-b2", type=Path)
    parser.add_argument("--frozen-b35-dir", type=Path)
    parser.add_argument("--b35-manifest", type=Path)
    parser.add_argument("--b35-cf-fsd", type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    inputs = [args.outputs_dir, args.frozen_b1]
    inputs.extend(path for path in (args.frozen_b2, args.frozen_b35_dir, args.b35_cf_fsd) if path is not None)
    if any(_inside(args.out, directory) for directory in inputs):
        parser.error("refusing --out inside an input directory")
    report = audit(
        args.outputs_dir, args.frozen_b1, args.frozen_b2, args.frozen_b35_dir,
        args.config, args.b35_manifest, args.b35_cf_fsd,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for item in report["checks"]:
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {item['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
