from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from synth_release import make_release


FL_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DIR = FL_ROOT / "phase_b3_local_centralized_xgb" / "kaggle"


def _load(name: str):
    path = KAGGLE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_b3_test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_packages_b3 = _load("build_packages_b3")
make_kernel_b3 = _load("make_kernel_b3")
preflight_contract = _load("preflight_contract")
run_phase_b3 = _load("run_phase_b3")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_b2_runner_is_discovered_and_loaded_by_file_path(tmp_path):
    mounted = (
        tmp_path / "input" / "code" / "phase_b2_direct_fedxgb" / "kaggle"
    )
    mounted.mkdir(parents=True)
    shutil.copy2(
        FL_ROOT / "phase_b2_direct_fedxgb" / "kaggle" / "run_phase_b2.py",
        mounted / "run_phase_b2.py",
    )
    found = run_phase_b3.locate_b2_runner(
        tmp_path / "input", extract_dir=tmp_path / "zip"
    )
    assert found == mounted / "run_phase_b2.py"
    assert run_phase_b3.load_b2_runner(found).XGBOOST_PIN == "xgboost==3.1.2"


def test_contract_failure_skips_full_and_writes_status(tmp_path):
    called = []

    def runner(stage, _context, _log, _timeout):
        called.append(stage)
        return stage != "contract", stage

    records, exit_code = run_phase_b3.orchestrate(
        ["contract", "full"], tmp_path, {"json_write": _json_write}, runner=runner
    )
    assert exit_code == 1
    assert called == ["contract"]
    assert [record["status"] for record in records] == ["FAIL", "SKIPPED"]
    assert (tmp_path / "stage_status.json").is_file()
    assert (tmp_path / "SUMMARY.json").is_file()


def test_full_failure_is_nonzero(tmp_path):
    records, exit_code = run_phase_b3.orchestrate(
        ["full"],
        tmp_path,
        {"json_write": _json_write},
        runner=lambda *_args: (False, "deliberate"),
    )
    assert records[0]["status"] == "FAIL"
    assert exit_code == 1


def test_make_kernel_metadata_and_idempotent_render(tmp_path):
    stages = ["env", "contract", "full"]
    make_kernel_b3.build_kernel("alice", "tag-1", tmp_path, stages)
    first = (tmp_path / "run_phase_b3.py").read_text(encoding="utf-8")
    make_kernel_b3.build_kernel("alice", "tag-1", tmp_path, stages)
    assert (tmp_path / "run_phase_b3.py").read_text(encoding="utf-8") == first
    ast.parse(first)
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == "alice/local-central-phase-b3-run"
    assert metadata["title"] == "local-central-phase-b3-run"
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is True
    assert metadata["enable_gpu"] is False
    assert metadata["dataset_sources"] == [
        "alice/tax-fraud-local-central-phase-b3-code",
        "alice/tax-fraud-v21-phase-b1-data",
    ]


def _fake_fl(root: Path) -> Path:
    fl = root / "fl"
    (fl / "kaggle_run").mkdir(parents=True)
    shutil.copy2(
        FL_ROOT / "kaggle_run" / "build_packages.py",
        fl / "kaggle_run" / "build_packages.py",
    )
    b2_kaggle = fl / "phase_b2_direct_fedxgb" / "kaggle"
    b2_kaggle.mkdir(parents=True)
    shutil.copy2(
        FL_ROOT / "phase_b2_direct_fedxgb" / "kaggle" / "build_packages_b2.py",
        b2_kaggle / "build_packages_b2.py",
    )
    (fl / "phase_b2_direct_fedxgb" / "keep.py").write_text(
        "KEEP_B2 = True\n", encoding="utf-8"
    )
    (fl / "src" / "pkg").mkdir(parents=True)
    (fl / "src" / "pkg" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (fl / "src" / "pkg" / "__pycache__").mkdir()
    (fl / "src" / "pkg" / "__pycache__" / "module.pyc").write_bytes(b"excluded")
    b3 = fl / "phase_b3_local_centralized_xgb"
    (b3 / "provenance").mkdir(parents=True)
    (b3 / "keep.py").write_text("KEEP_B3 = True\n", encoding="utf-8")
    (b3 / "provenance" / "frozen.txt").write_text("x", encoding="utf-8")
    (b3 / "b3_local_output").mkdir()
    (b3 / "b3_local_output" / "result.json").write_text("{}", encoding="utf-8")
    (fl / "pyproject.toml").write_text("[build-system]\n", encoding="utf-8")
    return fl


def test_build_package_exclusions_checksums_identity_and_metadata(tmp_path):
    fl = _fake_fl(tmp_path / "source")
    code = build_packages_b3.build_package(fl, tmp_path / "package", "alice")
    assert not any(path.name == "__pycache__" for path in code.rglob("*"))
    assert not (code / "phase_b3_local_centralized_xgb" / "provenance").exists()
    assert not (code / "phase_b3_local_centralized_xgb" / "b3_local_output").exists()
    assert (code / "phase_b2_direct_fedxgb" / "keep.py").is_file()
    assert (code / "phase_b3_local_centralized_xgb" / "keep.py").is_file()
    lines = (code / "CODE_SHA256.txt").read_text(encoding="utf-8").splitlines()
    covered = set()
    for line in lines:
        digest, name = line.split(" *./", 1)
        covered.add(name)
        assert hashlib.sha256((code / name).read_bytes()).hexdigest() == digest
    actual = {
        path.relative_to(code).as_posix()
        for path in code.rglob("*")
        if path.is_file()
        and path.relative_to(code).as_posix() not in build_packages_b3.GENERATED_FILES
    }
    assert covered == actual
    identity = json.loads((code / "CODE_IDENTITY.json").read_text(encoding="utf-8"))
    assert set(identity) == {
        "built_utc",
        "git_commit",
        "git_branch",
        "git_dirty",
        "file_count",
        "code_sha256_digest",
    }
    assert identity["file_count"] == len(lines)
    assert identity["code_sha256_digest"] == hashlib.sha256(
        (code / "CODE_SHA256.txt").read_bytes()
    ).hexdigest()
    metadata = json.loads((code / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == "alice/tax-fraud-local-central-phase-b3-code"
    assert metadata["isPrivate"] is True


def test_build_package_refuses_secret_looking_filename(tmp_path):
    fl = _fake_fl(tmp_path / "source")
    (fl / "src" / "kaggle.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="secret-looking"):
        build_packages_b3.build_package(fl, tmp_path / "package", "alice")


def _write_preflight_config(path: Path, tables: Path, contract: dict) -> None:
    value = {"run_name": "preflight-test", "tables": str(tables), "contract": contract}
    path.write_text(yaml.safe_dump(value), encoding="utf-8")


def test_preflight_contract_passes_and_rejects_wrong_audited_count(tmp_path):
    tables = make_release(tmp_path / "release", n_units=1500, seed=3)
    config = tmp_path / "b3.yaml"
    _write_preflight_config(config, tables, {})
    baseline = preflight_contract.check_contract(config)
    assert not baseline["zero_positive_states"]
    contract_keys = {
        "rows",
        "feature_count",
        "feature_names_sha256",
        "train_keys_sha256",
        "test_keys_sha256",
        "audited_rows",
        "audited_positives",
        "audited_by_client",
        "clients",
    }
    contract = {key: baseline[key] for key in contract_keys}
    _write_preflight_config(config, tables, contract)
    good_out = tmp_path / "good.json"
    assert preflight_contract.main(
        ["--config", str(config), "--out", str(good_out)]
    ) == 0

    contract["audited_rows"] += 1
    _write_preflight_config(config, tables, contract)
    bad_out = tmp_path / "bad.json"
    assert preflight_contract.main(
        ["--config", str(config), "--out", str(bad_out)]
    ) != 0
    bad = json.loads(bad_out.read_text(encoding="utf-8"))
    assert any("audited_rows" in item for item in bad["mismatches"])


def test_preflight_contract_rejects_state_with_zero_positives(tmp_path, monkeypatch):
    tables = make_release(tmp_path / "release", n_units=1500, seed=4)
    config = tmp_path / "b3.yaml"
    _write_preflight_config(config, tables, {})
    original = preflight_contract._contract_client_stats

    def with_zero(clients, labels):
        stats = original(clients, labels)
        stats["IL"] = {**stats["IL"], "positives": 0}
        return stats

    monkeypatch.setattr(preflight_contract, "_contract_client_stats", with_zero)
    out = tmp_path / "zero.json"
    assert preflight_contract.main(["--config", str(config), "--out", str(out)]) != 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["zero_positive_states"] == ["IL"]
    assert report["passed"] is False


def test_modules_import_cleanly():
    for module in (
        build_packages_b3,
        make_kernel_b3,
        preflight_contract,
        run_phase_b3,
    ):
        assert module is not None
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(FL_ROOT / "src"),
            str(FL_ROOT / "phase_b2_direct_fedxgb"),
            str(FL_ROOT / "phase_b3_local_centralized_xgb"),
            str(KAGGLE_DIR),
        ]
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import preflight_contract, run_phase_b3, make_kernel_b3, build_packages_b3",
        ],
        cwd=KAGGLE_DIR,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
