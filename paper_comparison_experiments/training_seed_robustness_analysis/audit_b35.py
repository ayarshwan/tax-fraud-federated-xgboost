"""Independent, artifact-only audit of the Phase B3.5 multi-seed runs."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from b35_config import load_b35_config
from taxsyn_fl.folds import balanced_audit_folds
from taxsyn_fl.manifest import sha256_file


PHASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PHASE_DIR / "configs" / "b35_seeds.yaml"
CHECK_NAMES = (
    "declared_seeds",
    "seed_recorded_everywhere",
    "cf_fsd_folds_fixed_across_seeds",
    "cf_fsd_folds_equal_frozen_b1",
    "fold_seed_independent_recomputation",
    "only_seed_varies",
    "environment_constant",
    "seed_has_effect",
    "completion_and_validation",
    "frozen_runs_untouched",
)
METHOD_DIRS = {"direct": "direct", "cf_fsd": "cf_fsd", "local_central": "b3"}
EXPECTED_B3_MODELS = {"CA", "FL", "IL", "NY", "TX", "centralized"}
ENV_KEYS = (
    "python", "platform", "numpy", "pandas", "xgboost",
    "xgboost_USE_FEDERATED", "xgboost_USE_OPENMP",
)
SEED_ENV_KEYS = (
    "linux_distro", "kernel", "python_version", "executable", "xgboost_version",
    "package_versions", "cpu_count", "sched_affinity_count",
    "multiprocessing_default_start_method",
)
SEED_ENV_BUILD_KEYS = ("USE_FEDERATED", "USE_OPENMP")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _drop_keys(value: Any, predicate: Callable[[str], bool]) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_keys(item, predicate)
            for key, item in value.items()
            if not predicate(str(key))
        }
    if isinstance(value, list):
        return [_drop_keys(item, predicate) for item in value]
    return value


def _assert_equal_across(label: str, values: list[tuple[int, Any]]) -> None:
    if not values:
        raise AssertionError(f"no {label} values found")
    first_seed, first = values[0]
    for seed, value in values[1:]:
        if value != first:
            raise AssertionError(f"{label} differs between seeds {first_seed} and {seed}")


def _seed_dirs(root: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for path in root.glob("seed_*"):
        suffix = path.name[5:]
        if path.is_dir() and suffix.isdigit():
            found[int(suffix)] = path
    return found


def _model_attribute_seeds(path: Path) -> list[Any]:
    root = _json(path)
    learner = root.get("learner", {}) if isinstance(root, dict) else {}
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


def _job_ok(job: Any, label: str) -> None:
    assert isinstance(job, dict), f"{label} job record missing"
    assert str(job.get("status", "")).lower() == "ok", f"{label} job status is {job.get('status')!r}"
    assert int(job.get("orphans_after_cleanup", -1)) == 0, f"{label} has orphan processes"


def _fold_frame(path: Path) -> pd.DataFrame:
    required = ["tax_unit_id", "tax_year", "state", "client_id", "audited", "audit_fold"]
    frame = pd.read_parquet(path, columns=required)
    assert list(frame.columns) == required
    return frame


def _fold_signature(frame: pd.DataFrame) -> tuple[list[list[Any]], list[int]]:
    keys = frame[["tax_unit_id", "tax_year", "state", "client_id", "audited"]]
    return keys.astype(object).where(pd.notna(keys), None).values.tolist(), frame["audit_fold"].astype(int).tolist()


def _fold_counts(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
    counts = frame.groupby(["client_id", "audit_fold"], dropna=False, sort=True).size()
    return [(str(client), int(fold), int(count)) for (client, fold), count in counts.items()]


def _teacher_counts(path: Path) -> list[tuple[int, int, int]]:
    records = _json(path)
    return sorted(
        (int(item["fold"]), int(item["training_audited_rows"]), int(item["held_out_audited_rows"]))
        for item in records
    )


def _params_by_method(run: Path, method: str) -> dict[str, Any]:
    if method == "direct":
        return {"direct": _json(run / "direct_training.json")["params"]}
    if method == "cf_fsd":
        return {
            f"teacher_fold{int(item['fold'])}": item["params"]
            for item in _json(run / "teachers.json")
        }
    return {
        str(name): record["params"]
        for name, record in _json(run / "training_summary.json")["models"].items()
    }


def _model_paths(run: Path, method: str) -> dict[str, Path]:
    if method == "direct":
        return {"direct": run / "models" / "direct.json"}
    if method == "cf_fsd":
        result = {"student": run / "models" / "student.json"}
        for item in _json(run / "teachers.json"):
            fold = int(item["fold"])
            result[f"teacher_fold{fold}"] = run / "models" / f"teacher_fold{fold}.json"
        return result
    return {
        str(name): run / "models" / ("centralized.json" if name == "centralized" else f"local_{name}.json")
        for name in _json(run / "training_summary.json")["models"]
    }


def audit(
    outputs_dir: str | Path,
    frozen_b1: str | Path,
    frozen_b2: str | Path,
    frozen_b3: str | Path,
    config: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Run every independent check and return a JSON-serializable report."""
    outputs = Path(outputs_dir)
    frozen = [Path(frozen_b1), Path(frozen_b2), Path(frozen_b3)]
    cfg = None
    config_error: Exception | None = None
    try:
        cfg = load_b35_config(config)
    except Exception as exc:
        config_error = exc
    directories = _seed_dirs(outputs)
    checks: list[dict[str, Any]] = []

    def run_check(name: str, function: Callable[[], str]) -> None:
        try:
            detail = function()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # collect every failure, including malformed/missing artifacts
            checks.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    def declared_seeds() -> str:
        if config_error is not None:
            raise RuntimeError(f"cannot load config: {config_error}")
        assert cfg is not None
        expected = set(cfg.seeds)
        assert len(cfg.seeds) == len(expected), "declared seeds are not distinct"
        assert 20260819 in expected, "original seed 20260819 is not declared"
        if Path(config).resolve() == DEFAULT_CONFIG.resolve():
            assert len(expected) == 5, f"default config declares {len(expected)} seeds, expected 5"
        assert set(directories) == expected, f"declared {sorted(expected)}; found {sorted(directories)}"
        for seed, seed_dir in directories.items():
            record = _json(seed_dir / "seed_record.json")
            assert int(record["seed"]) == seed, f"seed_{seed} records seed {record.get('seed')!r}"
            assert int(record["fold_seed"]) == cfg.fold_seed, f"seed_{seed} fold_seed mismatch"
        return f"declared and found seeds {sorted(expected)}; fold_seed {cfg.fold_seed}"

    def seed_recorded_everywhere() -> str:
        fields = 0
        for seed, seed_dir in sorted(directories.items()):
            for method, dirname in METHOD_DIRS.items():
                run = seed_dir / dirname
                assert int(_json(run / "run_config.json")["seed"]) == seed
                assert int(_json(run / "run_manifest.json")["config"]["seed"]) == seed
                if method == "direct":
                    records = [_json(run / "direct_training.json")]
                elif method == "cf_fsd":
                    records = _json(run / "teachers.json")
                else:
                    records = list(_json(run / "training_summary.json")["models"].values())
                for record in records:
                    assert int(record["seed"]) == seed
                    assert int(record["params"]["seed"]) == seed
                    fields += 2
                for model, path in _model_paths(run, method).items():
                    stored_values = _model_attribute_seeds(path)
                    for stored in stored_values:
                        assert int(stored) == seed, f"{method}/{model} learner attribute seed mismatch"
                        fields += 1
        return f"verified {fields} model-level seed fields plus configs and manifests"

    def folds_fixed() -> str:
        values = []
        counts = []
        teachers = []
        for seed, seed_dir in sorted(directories.items()):
            run = seed_dir / "cf_fsd"
            frame = _fold_frame(run / "pseudo_targets.parquet")
            values.append((seed, _fold_signature(frame)))
            counts.append((seed, _fold_counts(frame)))
            teachers.append((seed, _teacher_counts(run / "teachers.json")))
        _assert_equal_across("ordered fold assignments", values)
        _assert_equal_across("per-client fold counts", counts)
        _assert_equal_across("teacher audited row counts", teachers)
        return f"identical ordered assignments and counts across {len(values)} seeds"

    def folds_equal_frozen() -> str:
        reference = _fold_signature(_fold_frame(frozen[0] / "pseudo_targets.parquet"))
        for seed, seed_dir in sorted(directories.items()):
            actual = _fold_signature(_fold_frame(seed_dir / "cf_fsd" / "pseudo_targets.parquet"))
            assert actual == reference, f"seed {seed} differs from frozen B1 folds"
        return f"all {len(directories)} seed runs exactly match frozen B1 key order and folds"

    def recompute_folds() -> str:
        if config_error is not None:
            raise RuntimeError(f"cannot load config: {config_error}")
        assert cfg is not None
        frozen_frame = pd.read_parquet(
            frozen[0] / "pseudo_targets.parquet",
            columns=["client_id", "audited", "audit_fold", "observed_label"],
        )
        audited = frozen_frame.loc[frozen_frame["audited"].astype(bool)].copy().reset_index(drop=True)
        source = pd.DataFrame({
            "client_id": audited["client_id"].to_numpy(),
            "observed_positive_gap": audited["observed_label"].astype(int).to_numpy(),
        })
        expected = balanced_audit_folds(source, "client_id", "observed_positive_gap", n_folds=5, seed=cfg.fold_seed)
        alternate = balanced_audit_folds(source, "client_id", "observed_positive_gap", n_folds=5, seed=cfg.fold_seed + 1)
        assert not np.array_equal(expected, alternate), "fold_seed+1 produced identical folds; audit is not discriminating"
        frozen_stored = audited["audit_fold"].astype(int).to_numpy()
        assert np.array_equal(expected, frozen_stored), "frozen B1 folds do not recompute from fold_seed"
        for seed, seed_dir in sorted(directories.items()):
            frame = _fold_frame(seed_dir / "cf_fsd" / "pseudo_targets.parquet")
            stored = frame.loc[frame["audited"].astype(bool), "audit_fold"].astype(int).to_numpy()
            assert np.array_equal(expected, stored), f"seed {seed} folds do not match independent recomputation"
        return f"{len(expected)} audited folds recomputed; fold_seed+1 differs at {int(np.sum(expected != alternate))} rows"

    def only_seed_varies() -> str:
        comparisons = 0
        for method, dirname in METHOD_DIRS.items():
            configs = []
            manifest_configs = []
            contracts = []
            params: dict[str, list[tuple[int, Any]]] = {}
            for seed, seed_dir in sorted(directories.items()):
                run = seed_dir / dirname
                configs.append((seed, _drop_keys(_json(run / "run_config.json"), lambda key: key == "seed")))
                manifest_configs.append((seed, _drop_keys(
                    _json(run / "run_manifest.json")["config"], lambda key: key == "seed"
                )))
                contract_path = run / "data_contract.json"
                if contract_path.exists():
                    contracts.append((seed, _drop_keys(_json(contract_path), lambda key: "path" in key.lower() or "created" in key.lower())))
                for identity, value in _params_by_method(run, method).items():
                    params.setdefault(identity, []).append((seed, _drop_keys(value, lambda key: key == "seed")))
                # config_sha256 is intentionally not part of these projections: it is derived
                # from the seed-bearing config in manifests/metrics and therefore must vary.
            _assert_equal_across(f"{method} run_config excluding seed", configs)
            _assert_equal_across(f"{method} manifest config excluding seed", manifest_configs)
            comparisons += 2
            if contracts:
                _assert_equal_across(f"{method} data_contract", contracts)
                comparisons += 1
            for identity, values in params.items():
                _assert_equal_across(f"{method}/{identity} params excluding seed", values)
                comparisons += 1
        return f"{comparisons} config, contract, and parameter groups are constant after allowed removals"

    def environment_constant() -> str:
        values: list[tuple[int, Any]] = []
        seed_environment_values: list[tuple[int, Any]] = []
        for seed, seed_dir in sorted(directories.items()):
            per_method = []
            for method, dirname in METHOD_DIRS.items():
                environment = _json(seed_dir / dirname / "run_manifest.json")["environment"]
                missing = [key for key in ENV_KEYS if key not in environment]
                assert not missing, f"seed {seed} {method} environment missing {missing}"
                selected = {key: environment.get(key) for key in ENV_KEYS}
                assert selected["xgboost"] == "3.1.2", f"seed {seed} {method} xgboost is {selected['xgboost']!r}"
                assert selected["xgboost_USE_FEDERATED"] is True, f"seed {seed} {method} lacks federated XGBoost"
                per_method.append(selected)
            assert all(value == per_method[0] for value in per_method[1:]), f"seed {seed} environments differ across methods"
            record_environment = _json(seed_dir / "seed_record.json").get("environment", {})
            missing = [key for key in ENV_KEYS if key not in record_environment]
            assert not missing, f"seed {seed} seed_record environment missing {missing}"
            selected_record = {key: record_environment.get(key) for key in ENV_KEYS}
            assert selected_record == per_method[0], f"seed {seed} seed_record environment differs from manifests"
            seed_environment = seed_dir / "environment.json"
            if seed_environment.exists():
                raw_environment = _json(seed_environment)
                missing = [key for key in SEED_ENV_KEYS if key not in raw_environment]
                assert not missing, f"seed {seed} environment.json missing {missing}"
                build_info = raw_environment.get("xgboost_build_info")
                assert isinstance(build_info, dict), f"seed {seed} environment.json missing xgboost_build_info"
                missing_build = [key for key in SEED_ENV_BUILD_KEYS if key not in build_info]
                assert not missing_build, (
                    f"seed {seed} environment.json xgboost_build_info missing {missing_build}"
                )
                selected = {key: raw_environment[key] for key in SEED_ENV_KEYS}
                selected["xgboost_build_info"] = {
                    key: build_info[key] for key in SEED_ENV_BUILD_KEYS
                }
                assert selected["xgboost_version"] == "3.1.2", (
                    f"seed {seed} environment.json xgboost_version is {selected['xgboost_version']!r}"
                )
                assert selected["xgboost_build_info"]["USE_FEDERATED"] is True, (
                    f"seed {seed} environment.json lacks federated XGBoost"
                )
                assert selected["python_version"] == per_method[0]["python"], (
                    f"seed {seed} environment.json python_version differs from manifests"
                )
                assert selected["xgboost_version"] == per_method[0]["xgboost"], (
                    f"seed {seed} environment.json xgboost_version differs from manifests"
                )
                assert (
                    selected["xgboost_build_info"]["USE_FEDERATED"]
                    == per_method[0]["xgboost_USE_FEDERATED"]
                ), f"seed {seed} environment.json USE_FEDERATED differs from manifests"
                seed_environment_values.append((seed, selected))
            values.append((seed, per_method[0]))
        _assert_equal_across("environment", values)
        if seed_environment_values:
            _assert_equal_across("seed-level environment.json", seed_environment_values)
        return (
            f"environment constant across {len(values)} seeds and all methods; "
            f"{len(seed_environment_values)} seed-level environment.json files checked; "
            "XGBoost 3.1.2 federated"
        )

    def seed_has_effect() -> str:
        groups: dict[str, list[tuple[int, str]]] = {}
        for seed, seed_dir in sorted(directories.items()):
            for method, dirname in METHOD_DIRS.items():
                paths = _model_paths(seed_dir / dirname, method)
                if method == "local_central":
                    assert set(paths) == EXPECTED_B3_MODELS, (
                        f"seed {seed} B3 models are {sorted(paths)}, expected {sorted(EXPECTED_B3_MODELS)}"
                    )
                for model, path in paths.items():
                    assert path.is_file(), f"missing model {path}"
                    groups.setdefault(f"{method}/{model}", []).append((seed, sha256_file(path)))
        details = []
        failures = []
        for model, values in sorted(groups.items()):
            if len(values) != len(directories):
                failures.append(f"{model} present for {len(values)}/{len(directories)} seeds")
            equal_pairs = [(a, b) for (a, ha), (b, hb) in combinations(values, 2) if ha == hb]
            distinct = len({digest for _, digest in values})
            details.append(f"{model}={distinct}")
            if equal_pairs:
                failures.append(f"{model} equal-hash seed pairs {equal_pairs}")
        assert not failures, "; ".join(failures) + "; distinct hashes: " + ", ".join(details)
        return "distinct hashes: " + ", ".join(details)

    def completion() -> str:
        for seed, seed_dir in sorted(directories.items()):
            record = _json(seed_dir / "seed_record.json")
            assert str(record.get("status", "")).upper() == "PASS", f"seed {seed} status is {record.get('status')!r}"
            for method, dirname in METHOD_DIRS.items():
                method_record = record.get("methods", {}).get(method, {})
                assert method_record.get("validation_passed") is True, f"seed {seed} {method} validation_passed is not true"
                report = _json(seed_dir / dirname / "validation_report.json")
                assert report.get("passed") is True, f"seed {seed} {method} validation report failed"
            direct = _json(seed_dir / "direct" / "direct_training.json")
            _job_ok(direct.get("job"), f"seed {seed} direct")
            _job_ok(_json(seed_dir / "direct" / "run_manifest.json").get("job"), f"seed {seed} direct manifest")
            cf_run = seed_dir / "cf_fsd"
            manifest = _json(cf_run / "run_manifest.json")
            _job_ok(manifest.get("student_job"), f"seed {seed} CF-FSD student")
            teachers = _json(cf_run / "teachers.json")
            assert len(teachers) == 5, f"seed {seed} has {len(teachers)} teachers, expected 5"
            assert sorted(int(item["fold"]) for item in teachers) == list(range(5)), f"seed {seed} teacher folds are not 0..4"
            for item in teachers:
                _job_ok(item.get("job"), f"seed {seed} teacher {item.get('fold')}")
        return f"{len(directories)} seeds passed validation; direct=1 and CF-FSD=6 federated jobs per seed"

    def frozen_untouched() -> str:
        verified = 0
        for label, run in zip(("B1", "B2", "B3"), frozen):
            manifest = _json(run / "run_manifest.json")
            artifacts = manifest.get("artifacts")
            assert isinstance(artifacts, dict) and artifacts, f"{label} manifest has no artifacts"
            for relative, record in artifacts.items():
                path = run / relative
                assert path.is_file(), f"{label} artifact missing: {relative}"
                assert sha256_file(path) == record["sha256"], f"{label} artifact hash mismatch: {relative}"
                verified += 1
        return f"verified {verified} frozen artifact hashes from B1/B2/B3 manifests"

    functions = (
        declared_seeds, seed_recorded_everywhere, folds_fixed, folds_equal_frozen,
        recompute_folds, only_seed_varies, environment_constant, seed_has_effect,
        completion, frozen_untouched,
    )
    for name, function in zip(CHECK_NAMES, functions):
        run_check(name, function)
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
    parser.add_argument("--frozen-b2", required=True, type=Path)
    parser.add_argument("--frozen-b3", required=True, type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    inputs = (args.outputs_dir, args.frozen_b1, args.frozen_b2, args.frozen_b3)
    if any(_inside(args.out, directory) for directory in inputs):
        parser.error("refusing --out inside an input directory")
    report = audit(args.outputs_dir, args.frozen_b1, args.frozen_b2, args.frozen_b3, args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['name']}: {check['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
