from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from audit_b35 import CHECK_NAMES, audit, main
from taxsyn_fl.folds import balanced_audit_folds
from taxsyn_fl.manifest import sha256_file


SEEDS = (20260819, 20260820, 20260821)
STATES = ("CA", "FL", "IL", "NY", "TX")
ENVIRONMENT = {
    "python": "3.11.9",
    "platform": "fixture-os",
    "numpy": "2.1.0",
    "pandas": "2.2.0",
    "xgboost": "3.1.2",
    "xgboost_USE_FEDERATED": True,
    "xgboost_USE_OPENMP": True,
}
SEED_ENVIRONMENT = {
    "linux_distro": "fixture-linux",
    "kernel": "fixture-kernel",
    "python_version": "3.11.9",
    "executable": "/usr/bin/python",
    "xgboost_version": "3.1.2",
    "xgboost_build_info": {
        "USE_FEDERATED": True,
        "USE_OPENMP": True,
        "OTHER_BUILD_DETAIL": "ignored",
    },
    "package_versions": {
        "pandas": "2.2.0",
        "pyarrow": "17.0.0",
        "numpy": "2.1.0",
        "scikit-learn": "1.5.0",
        "psutil": "6.0.0",
    },
    "cpu_count": 4,
    "sched_affinity_count": 4,
    "memory": {"MemTotal": 16_000_000, "MemAvailable": 8_000_000},
    "multiprocessing_default_start_method": "fork",
}


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _model(path: Path, seed: int, identity: str) -> None:
    # Deliberately omit learner.attributes.seed: the production auditor checks it when present.
    _write_json(path, {"learner": {"attributes": {}}, "fixture": f"{identity}-{seed}"})


def _job() -> dict:
    return {"status": "ok", "orphans_after_cleanup": 0}


def _pseudo() -> pd.DataFrame:
    rows = []
    for client_number, client in enumerate(STATES):
        for number in range(20):
            rows.append({
                "tax_unit_id": client_number * 100 + number,
                "tax_year": 2020 + number % 3,
                "state": client,
                "client_id": client,
                "audited": True,
                "observed_label": int(number % 4 == 0),
                "base_score": 0.2,
                "propensity": 0.1,
                "pseudo_target": 0.3,
            })
    frame = pd.DataFrame(rows)
    folds = balanced_audit_folds(
        frame.rename(columns={"observed_label": "observed_positive_gap"}),
        "client_id", "observed_positive_gap", n_folds=5, seed=20260819,
    )
    frame.insert(5, "audit_fold", folds)
    return frame


def _manifest(run: Path, seed: int, *, student: bool = False) -> dict:
    value = {"config": {"seed": seed}, "environment": dict(ENVIRONMENT), "artifacts": {}}
    if student:
        value["student_job"] = _job()
    return value


def _make_frozen(run: Path, filename: str, content: str) -> None:
    run.mkdir(parents=True)
    artifact = run / filename
    artifact.write_text(content, encoding="utf-8")
    _write_json(run / "run_manifest.json", {
        "artifacts": {filename: {"sha256": sha256_file(artifact), "bytes": artifact.stat().st_size}}
    })


@pytest.fixture()
def tree(tmp_path: Path) -> dict[str, Path]:
    outputs = tmp_path / "outputs"
    frozen_b1, frozen_b2, frozen_b3 = (tmp_path / name for name in ("frozen_b1", "frozen_b2", "frozen_b3"))
    frozen_b1.mkdir()
    pseudo = _pseudo()
    pseudo.to_parquet(frozen_b1 / "pseudo_targets.parquet", index=False)
    _write_json(frozen_b1 / "run_manifest.json", {
        "artifacts": {
            "pseudo_targets.parquet": {
                "sha256": sha256_file(frozen_b1 / "pseudo_targets.parquet"),
                "bytes": (frozen_b1 / "pseudo_targets.parquet").stat().st_size,
            }
        }
    })
    _make_frozen(frozen_b2, "frozen.txt", "B2 frozen")
    _make_frozen(frozen_b3, "frozen.txt", "B3 frozen")

    config = tmp_path / "seeds.yaml"
    config.write_text(yaml.safe_dump({
        "seeds": list(SEEDS),
        "fold_seed": 20260819,
        "methods": ["direct", "cf_fsd", "local_central"],
        "configs": {"direct": "unused", "cf_fsd": "unused", "local_central": "unused"},
    }), encoding="utf-8")

    for seed in SEEDS:
        seed_dir = outputs / f"seed_{seed}"
        method_status = {
            method: {"status": "PASS", "validation_passed": True}
            for method in ("direct", "cf_fsd", "local_central")
        }
        _write_json(seed_dir / "seed_record.json", {
            "seed": seed, "fold_seed": 20260819, "status": "PASS", "methods": method_status,
            "environment": dict(ENVIRONMENT),
        })
        _write_json(seed_dir / "environment.json", SEED_ENVIRONMENT)
        common_config = {"seed": seed, "tables": "same/tables", "rounds": 3, "xgb_params": {"eta": 0.1}}
        contract = {"release": "fixture", "source_path": "ignored/per-seed", "created_utc": f"seed-{seed}"}

        direct = seed_dir / "direct"
        _write_json(direct / "run_config.json", common_config)
        direct_manifest = _manifest(direct, seed)
        direct_manifest["job"] = _job()
        _write_json(direct / "run_manifest.json", direct_manifest)
        _write_json(direct / "data_contract.json", contract)
        _write_json(direct / "metrics.json", {"config_sha256": f"direct-{seed}"})
        _write_json(direct / "direct_training.json", {
            "seed": seed, "params": {"seed": seed, "eta": 0.1}, "job": _job(),
        })
        _model(direct / "models" / "direct.json", seed, "direct")
        _write_json(direct / "validation_report.json", {"passed": True})

        cf = seed_dir / "cf_fsd"
        _write_json(cf / "run_config.json", {**common_config, "folds": 5})
        _write_json(cf / "run_manifest.json", _manifest(cf, seed, student=True))
        _write_json(cf / "data_contract.json", contract)
        _write_json(cf / "metrics.json", {"config_sha256": f"cf-{seed}"})
        pseudo.to_parquet(cf / "pseudo_targets.parquet", index=False)
        teachers = []
        for fold in range(5):
            held = int((pseudo["audit_fold"] == fold).sum())
            teachers.append({
                "fold": fold, "clients": {}, "training_audited_rows": len(pseudo) - held,
                "held_out_audited_rows": held, "held_out_fold_excluded": fold,
                "params": {"seed": seed, "eta": 0.1}, "seed": seed,
                "sha256": f"recorded-{seed}-{fold}", "job": _job(),
            })
            _model(cf / "models" / f"teacher_fold{fold}.json", seed, f"teacher-{fold}")
        _write_json(cf / "teachers.json", teachers)
        _model(cf / "models" / "student.json", seed, "student")
        _write_json(cf / "validation_report.json", {"passed": True})

        b3 = seed_dir / "b3"
        _write_json(b3 / "run_config.json", common_config)
        _write_json(b3 / "run_manifest.json", _manifest(b3, seed))
        _write_json(b3 / "data_contract.json", contract)
        _write_json(b3 / "metrics.json", {"config_sha256": f"b3-{seed}"})
        models = {}
        for name in (*STATES, "centralized"):
            models[name] = {"seed": seed, "params": {"seed": seed, "eta": 0.1}, "model_sha256": "fixture"}
            filename = "centralized.json" if name == "centralized" else f"local_{name}.json"
            _model(b3 / "models" / filename, seed, name)
        _write_json(b3 / "training_summary.json", {"models": models})
        _write_json(b3 / "validation_report.json", {"passed": True})

    return {
        "outputs": outputs, "b1": frozen_b1, "b2": frozen_b2, "b3": frozen_b3,
        "config": config, "root": tmp_path,
    }


def _audit(tree) -> dict:
    return audit(tree["outputs"], tree["b1"], tree["b2"], tree["b3"], tree["config"])


def _failed(report: dict) -> set[str]:
    return {item["name"] for item in report["checks"] if not item["passed"]}


def test_valid_tree_passes_every_check(tree):
    report = _audit(tree)
    assert report["passed"] is True
    assert [item["name"] for item in report["checks"]] == list(CHECK_NAMES)


def test_run_config_seed_tamper_fails_only_recording(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "direct" / "run_config.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["seed"] += 9
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"seed_recorded_everywhere"}


def test_fold_tamper_fails_the_three_fold_checks(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "cf_fsd" / "pseudo_targets.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "audit_fold"] = (int(frame.loc[0, "audit_fold"]) + 1) % 5
    frame.to_parquet(path, index=False)
    assert _failed(_audit(tree)) == {
        "cf_fsd_folds_fixed_across_seeds", "cf_fsd_folds_equal_frozen_b1",
        "fold_seed_independent_recomputation",
    }


def test_non_seed_param_tamper_fails_only_seed_varies(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "direct" / "direct_training.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["params"]["eta"] = 0.2
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"only_seed_varies"}


def test_environment_tamper_fails_only_environment(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "direct" / "run_manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["environment"]["xgboost"] = "0.0.0"
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"environment_constant"}


def test_seed_environment_xgboost_version_tamper_fails_only_environment(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "environment.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["xgboost_version"] = "0.0.0"
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"environment_constant"}


def test_seed_environment_package_version_tamper_fails_only_environment(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "environment.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["package_versions"]["numpy"] = "0.0.0"
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"environment_constant"}


def test_seed_environment_memory_difference_passes(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "environment.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["memory"]["MemAvailable"] -= 1
    _write_json(path, value)
    assert _audit(tree)["passed"] is True


def test_missing_seed_environment_is_informational(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "environment.json"
    path.unlink()
    report = _audit(tree)
    assert report["passed"] is True
    detail = next(item["detail"] for item in report["checks"] if item["name"] == "environment_constant")
    assert "2 seed-level environment.json files checked" in detail


def test_equal_model_hash_fails_only_seed_effect(tree):
    first = tree["outputs"] / f"seed_{SEEDS[0]}" / "direct" / "models" / "direct.json"
    second = tree["outputs"] / f"seed_{SEEDS[1]}" / "direct" / "models" / "direct.json"
    shutil.copyfile(first, second)
    assert _failed(_audit(tree)) == {"seed_has_effect"}


def test_validation_false_fails_only_completion(tree):
    path = tree["outputs"] / f"seed_{SEEDS[1]}" / "seed_record.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["methods"]["direct"]["validation_passed"] = False
    _write_json(path, value)
    assert _failed(_audit(tree)) == {"completion_and_validation"}


def test_frozen_artifact_tamper_fails_only_frozen_check(tree):
    (tree["b2"] / "frozen.txt").write_text("tampered", encoding="utf-8")
    assert _failed(_audit(tree)) == {"frozen_runs_untouched"}


def test_missing_declared_seed_fails_only_declaration(tree):
    shutil.rmtree(tree["outputs"] / f"seed_{SEEDS[-1]}")
    assert _failed(_audit(tree)) == {"declared_seeds"}


def test_cli_exit_codes_and_json_output(tree, capsys):
    output = tree["root"] / "reports" / "audit.json"
    args = [
        "--outputs-dir", str(tree["outputs"]), "--frozen-b1", str(tree["b1"]),
        "--frozen-b2", str(tree["b2"]), "--frozen-b3", str(tree["b3"]),
        "--config", str(tree["config"]), "--out", str(output),
    ]
    assert main(args) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["passed"] is True
    assert len(capsys.readouterr().out.strip().splitlines()) == len(CHECK_NAMES)

    record = tree["outputs"] / f"seed_{SEEDS[0]}" / "seed_record.json"
    value = json.loads(record.read_text(encoding="utf-8"))
    value["status"] = "FAIL"
    _write_json(record, value)
    assert main(args) == 1
    assert json.loads(output.read_text(encoding="utf-8"))["passed"] is False


def test_cli_refuses_output_inside_input_tree(tree):
    with pytest.raises(SystemExit) as exc:
        main([
            "--outputs-dir", str(tree["outputs"]), "--frozen-b1", str(tree["b1"]),
            "--frozen-b2", str(tree["b2"]), "--frozen-b3", str(tree["b3"]),
            "--config", str(tree["config"]), "--out", str(tree["outputs"] / "audit.json"),
        ])
    assert exc.value.code == 2
