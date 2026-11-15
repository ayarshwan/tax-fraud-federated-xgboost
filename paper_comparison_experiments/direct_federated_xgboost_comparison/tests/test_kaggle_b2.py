from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from synth_release import make_release


FL_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DIR = FL_ROOT / "phase_b2_direct_fedxgb" / "kaggle"
if str(KAGGLE_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_DIR))

import build_packages_b2  # noqa: E402
import make_kernel_b2  # noqa: E402
import preflight_contract  # noqa: E402
import run_phase_b2  # noqa: E402


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_b1_runner_is_discovered_and_loaded_by_file_path(tmp_path):
    mounted = tmp_path / "input" / "code" / "kaggle_run"
    mounted.mkdir(parents=True)
    shutil.copy2(FL_ROOT / "kaggle_run" / "run_phase_b1.py", mounted / "run_phase_b1.py")
    found = run_phase_b2.locate_b1_runner(tmp_path / "input", extract_dir=tmp_path / "zip")
    assert found == mounted / "run_phase_b1.py"
    assert run_phase_b2.load_b1_runner(found).XGBOOST_PIN == "xgboost==3.1.2"


@pytest.mark.parametrize("failed_stage", ["contract", "smoke"])
def test_gate_failure_skips_full_and_writes_status(tmp_path, failed_stage):
    called = []

    def runner(stage, _context, _log, _timeout):
        called.append(stage)
        return stage != failed_stage, stage

    stages = ["contract", "smoke", "full"] if failed_stage == "contract" else ["smoke", "full"]
    records, exit_code = run_phase_b2.orchestrate(
        stages, tmp_path, {"json_write": _json_write}, runner=runner
    )
    assert exit_code == 1
    assert records[-1]["stage"] == "full" and records[-1]["status"] == "SKIPPED"
    assert (tmp_path / "stage_status.json").is_file()
    assert (tmp_path / "SUMMARY.json").is_file()


def test_full_failure_is_nonzero(tmp_path):
    records, exit_code = run_phase_b2.orchestrate(
        ["full"],
        tmp_path,
        {"json_write": _json_write},
        runner=lambda *_args: (False, "deliberate"),
    )
    assert records[0]["status"] == "FAIL"
    assert exit_code == 1


def test_make_kernel_metadata_and_idempotent_render(tmp_path):
    stages = ["env", "contract", "full"]
    make_kernel_b2.build_kernel("alice", "tag-1", tmp_path, stages)
    first = (tmp_path / "run_phase_b2.py").read_text(encoding="utf-8")
    make_kernel_b2.build_kernel("alice", "tag-1", tmp_path, stages)
    assert (tmp_path / "run_phase_b2.py").read_text(encoding="utf-8") == first
    ast.parse(first)
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is True
    assert metadata["enable_gpu"] is False
    assert metadata["dataset_sources"] == [
        "alice/tax-fraud-direct-phase-b2-code",
        "alice/tax-fraud-v21-phase-b1-data",
    ]
    assert "secret" not in json.dumps(metadata).lower()


def _fake_fl(root: Path) -> Path:
    fl = root / "fl"
    (fl / "kaggle_run").mkdir(parents=True)
    shutil.copy2(FL_ROOT / "kaggle_run" / "build_packages.py", fl / "kaggle_run" / "build_packages.py")
    (fl / "src" / "pkg").mkdir(parents=True)
    (fl / "src" / "pkg" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (fl / "src" / "pkg" / "__pycache__").mkdir()
    (fl / "src" / "pkg" / "__pycache__" / "module.pyc").write_bytes(b"excluded")
    (fl / "phase_b2_direct_fedxgb" / "provenance").mkdir(parents=True)
    (fl / "phase_b2_direct_fedxgb" / "keep.py").write_text("KEEP = True\n", encoding="utf-8")
    (fl / "phase_b2_direct_fedxgb" / "provenance" / "frozen.txt").write_text("x")
    (fl / "phase_b2_direct_fedxgb" / "results").mkdir()
    (fl / "phase_b2_direct_fedxgb" / "results" / "local.json").write_text("{}")
    (fl / "pyproject.toml").write_text("[build-system]\n", encoding="utf-8")
    return fl


def test_build_package_exclusions_checksums_identity_and_metadata(tmp_path):
    fl = _fake_fl(tmp_path / "source")
    code = build_packages_b2.build_package(fl, tmp_path / "package", "alice")
    assert not any(path.name == "__pycache__" for path in code.rglob("*"))
    assert not (code / "phase_b2_direct_fedxgb" / "provenance").exists()
    assert not (code / "phase_b2_direct_fedxgb" / "results").exists()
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
        and path.relative_to(code).as_posix() not in build_packages_b2.GENERATED_FILES
    }
    assert covered == actual
    identity = json.loads((code / "CODE_IDENTITY.json").read_text(encoding="utf-8"))
    assert set(identity) == {
        "built_utc", "git_commit", "git_branch", "git_dirty", "file_count",
        "code_sha256_digest",
    }
    assert identity["file_count"] == len(lines)
    assert identity["code_sha256_digest"] == hashlib.sha256(
        (code / "CODE_SHA256.txt").read_bytes()
    ).hexdigest()
    metadata = json.loads((code / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert metadata["isPrivate"] is True


def test_build_package_refuses_secret_looking_filename(tmp_path):
    fl = _fake_fl(tmp_path / "source")
    (fl / "src" / "kaggle.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="secret-looking"):
        build_packages_b2.build_package(fl, tmp_path / "package", "alice")


def test_code_identity_mismatch_fails_env_before_b1_stage(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    source = code / "source.py"
    source.write_text("original\n", encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = f"{digest} *./source.py\n"
    (code / "CODE_SHA256.txt").write_text(manifest, encoding="utf-8", newline="\n")
    (code / "CODE_IDENTITY.json").write_text(
        json.dumps(
            {
                "file_count": 1,
                "code_sha256_digest": hashlib.sha256(manifest.encode()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    source.write_text("changed\n", encoding="utf-8")
    rb1 = SimpleNamespace(
        _stage_env=lambda *_args: pytest.fail("B1 env must not run"),
        _json_write=_json_write,
    )
    context = {"code": code, "out": tmp_path / "out", "rb1": rb1}
    records, exit_code = run_phase_b2.orchestrate(["env", "full"], context["out"], context)
    assert exit_code == 1
    assert [record["status"] for record in records] == ["FAIL", "SKIPPED"]
    assert "identity" in records[0]["detail"]
    report = json.loads((context["out"] / "code_identity.json").read_text(encoding="utf-8"))
    assert report["checksum_passed"] is False


def _write_preflight_config(path: Path, tables: Path, contract: dict) -> None:
    value = {"run_name": "preflight-test", "tables": str(tables), "contract": contract}
    path.write_text(yaml.safe_dump(value), encoding="utf-8")


def test_preflight_passes_consistent_contract_and_names_mismatch(tmp_path, monkeypatch):
    tables = make_release(tmp_path / "release", n_units=150, seed=3)
    config = tmp_path / "direct.yaml"
    _write_preflight_config(config, tables, {})
    monkeypatch.setattr(preflight_contract.xgb, "build_info", lambda: {"USE_FEDERATED": True})
    baseline = preflight_contract.check_contract(config)
    contract_keys = {
        "rows", "feature_count", "feature_names_sha256", "train_keys_sha256",
        "test_keys_sha256", "audited_rows", "audited_positives", "audited_by_client", "clients",
    }
    contract = {key: baseline[key] for key in contract_keys}
    _write_preflight_config(config, tables, contract)
    good_out = tmp_path / "good.json"
    assert preflight_contract.main(["--config", str(config), "--out", str(good_out)]) == 0
    assert json.loads(good_out.read_text(encoding="utf-8"))["passed"] is True

    contract["audited_rows"] += 1
    _write_preflight_config(config, tables, contract)
    bad_out = tmp_path / "bad.json"
    assert preflight_contract.main(["--config", str(config), "--out", str(bad_out)]) != 0
    bad = json.loads(bad_out.read_text(encoding="utf-8"))
    assert bad["passed"] is False
    assert any("audited_rows" in item for item in bad["mismatches"])


def test_run_direct_help_and_modules_import_cleanly():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(FL_ROOT / "src"), str(FL_ROOT / "phase_b2_direct_fedxgb")]
    )
    result = subprocess.run(
        [sys.executable, str(FL_ROOT / "phase_b2_direct_fedxgb" / "run_direct.py"), "--help"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0 and "--config" in result.stdout and "--out" in result.stdout
    for name in (
        "contract_utils",
        "direct_config",
        "direct_b2",
        "run_direct",
        "validate_direct",
        "compare_direct_vs_cf_fsd",
        "compare_repro",
        "preflight_contract",
        "run_phase_b2",
        "make_kernel_b2",
        "build_packages_b2",
    ):
        assert importlib.import_module(name) is not None
