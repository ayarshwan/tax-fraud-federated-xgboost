from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


FL_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DIR = FL_ROOT / "phase_b35_multiseed_xgb" / "kaggle"


def _load(name: str):
    path = KAGGLE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_b35_test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_packages_b35 = _load("build_packages_b35")
make_kernel_b35 = _load("make_kernel_b35")
run_phase_b35 = _load("run_phase_b35")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_b3_runner_is_discovered_and_loaded_by_file_path(tmp_path):
    mounted = (
        tmp_path
        / "input"
        / "code"
        / "phase_b3_local_centralized_xgb"
        / "kaggle"
    )
    mounted.mkdir(parents=True)
    shutil.copy2(
        FL_ROOT / "phase_b3_local_centralized_xgb" / "kaggle" / "run_phase_b3.py",
        mounted / "run_phase_b3.py",
    )
    found = run_phase_b35.locate_b3_runner(
        tmp_path / "input", extract_dir=tmp_path / "zip"
    )
    assert found == mounted / "run_phase_b3.py"
    assert run_phase_b35.load_b3_runner(found).XGBOOST_PIN == "xgboost==3.1.2"


@pytest.mark.parametrize("failed_gate", ["contract", "smoke"])
def test_gate_failure_skips_seeds_and_writes_status(tmp_path, failed_gate):
    called = []

    def runner(stage, _context, _log, _timeout):
        called.append(stage)
        return stage != failed_gate, stage

    stages = [failed_gate, "smoke", "seeds"] if failed_gate == "contract" else ["smoke", "seeds"]
    records, exit_code = run_phase_b35.orchestrate(
        stages, tmp_path, {"json_write": _json_write}, runner=runner
    )
    assert exit_code == 1
    assert called == [failed_gate]
    assert records[-1]["status"] == "SKIPPED"
    assert (tmp_path / "stage_status.json").is_file()
    assert (tmp_path / "SUMMARY.json").is_file()


def test_seed_stage_attempts_all_and_persists_after_each(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "environment.json").write_text("{}", encoding="utf-8")
    (out / "code_identity.json").write_text("{}", encoding="utf-8")
    calls = []
    writes = []

    def run_logged(command, log, **kwargs):
        seed = int(command[command.index("--seed") + 1])
        calls.append((seed, kwargs["timeout"], log))
        return SimpleNamespace(returncode=7 if seed == 20260820 else 0, stdout="")

    def tracked_write(path, value):
        writes.append((path.name, json.loads(json.dumps(value))))
        _json_write(path, value)

    ctx = {
        "out": out,
        "code": tmp_path / "code",
        "data": tmp_path / "data",
        "rb1": SimpleNamespace(_run_logged=run_logged),
        "json_write": tracked_write,
        "seeds": [20260819, 20260820, 20260821],
    }
    passed, detail = run_phase_b35._stage_seeds(
        ctx, out / "logs" / "seeds.log", 999999
    )
    assert passed is False
    assert [item[0] for item in calls] == [20260819, 20260820, 20260821]
    assert all(item[1] == 10800 for item in calls)
    seed_writes = [value for name, value in writes if name == "seeds_status.json"]
    assert [len(value) for value in seed_writes] == [1, 2, 3]
    assert [item["status"] for item in seed_writes[-1]] == ["PASS", "FAIL", "PASS"]
    assert "20260820=FAIL" in detail
    for seed in ctx["seeds"]:
        assert (out / f"seed_{seed}" / "environment.json").is_file()
        assert (out / f"seed_{seed}" / "code_identity.json").is_file()


def test_make_kernel_metadata_render_idempotence_and_seed_substitution(tmp_path):
    stages = ["env", "contract", "smoke", "seeds"]
    seeds = [20260819, 20260822]
    make_kernel_b35.build_kernel("alice", "tag-1", tmp_path, stages, seeds)
    first = (tmp_path / "run_phase_b35.py").read_text(encoding="utf-8")
    make_kernel_b35.build_kernel("alice", "tag-1", tmp_path, stages, seeds)
    assert (tmp_path / "run_phase_b35.py").read_text(encoding="utf-8") == first
    tree = ast.parse(first)
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"RUN_TAG", "STAGES", "SEEDS"}
    }
    assert assignments == {"RUN_TAG": "tag-1", "STAGES": stages, "SEEDS": seeds}
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == "alice/multiseed-phase-b35-run"
    assert metadata["title"] == "multiseed-phase-b35-run"
    assert metadata["code_file"] == "run_phase_b35.py"
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is True
    assert metadata["enable_gpu"] is False
    assert metadata["dataset_sources"] == [
        "alice/tax-fraud-multiseed-phase-b35-code",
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
    (fl / "phase_b2_direct_fedxgb" / "provenance").mkdir()
    (fl / "phase_b2_direct_fedxgb" / "provenance" / "old.txt").write_text(
        "x", encoding="utf-8"
    )
    b3_kaggle = fl / "phase_b3_local_centralized_xgb" / "kaggle"
    b3_kaggle.mkdir(parents=True)
    shutil.copy2(
        FL_ROOT / "phase_b3_local_centralized_xgb" / "kaggle" / "build_packages_b3.py",
        b3_kaggle / "build_packages_b3.py",
    )
    (fl / "phase_b3_local_centralized_xgb" / "keep.py").write_text(
        "KEEP_B3 = True\n", encoding="utf-8"
    )
    (fl / "src" / "pkg").mkdir(parents=True)
    (fl / "src" / "pkg" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (fl / "src" / "pkg" / "__pycache__").mkdir()
    (fl / "src" / "pkg" / "__pycache__" / "module.pyc").write_bytes(b"excluded")
    b35 = fl / "phase_b35_multiseed_xgb"
    (b35 / "provenance").mkdir(parents=True)
    (b35 / "keep.py").write_text("KEEP_B35 = True\n", encoding="utf-8")
    (b35 / "provenance" / "notes.txt").write_text("x", encoding="utf-8")
    (b35 / "b35_local_output").mkdir()
    (b35 / "b35_local_output" / "result.json").write_text("{}", encoding="utf-8")
    (fl / "pyproject.toml").write_text("[build-system]\n", encoding="utf-8")
    return fl


def test_build_package_exclusions_checksums_identity_and_metadata(tmp_path):
    fl = _fake_fl(tmp_path / "source")
    code = build_packages_b35.build_package(fl, tmp_path / "package", "alice")
    assert not any(path.name == "__pycache__" for path in code.rglob("*"))
    assert not (code / "phase_b2_direct_fedxgb" / "provenance").exists()
    assert not (code / "phase_b35_multiseed_xgb" / "provenance").exists()
    assert not (code / "phase_b35_multiseed_xgb" / "b35_local_output").exists()
    for phase in (
        "phase_b2_direct_fedxgb",
        "phase_b3_local_centralized_xgb",
        "phase_b35_multiseed_xgb",
    ):
        assert (code / phase / "keep.py").is_file()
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
        and path.relative_to(code).as_posix() not in build_packages_b35.GENERATED_FILES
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
    assert metadata["id"] == "alice/tax-fraud-multiseed-phase-b35-code"
    assert metadata["isPrivate"] is True


def test_build_package_refuses_secret_looking_filename(tmp_path):
    fl = _fake_fl(tmp_path / "source")
    (fl / "src" / "kaggle.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="secret-looking"):
        build_packages_b35.build_package(fl, tmp_path / "package", "alice")


def test_modules_import_cleanly():
    for module in (build_packages_b35, make_kernel_b35, run_phase_b35):
        assert module is not None
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(FL_ROOT / "src"),
            str(FL_ROOT / "phase_b2_direct_fedxgb"),
            str(FL_ROOT / "phase_b3_local_centralized_xgb"),
            str(FL_ROOT / "phase_b35_multiseed_xgb"),
            str(KAGGLE_DIR),
        ]
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import run_phase_b35, make_kernel_b35, build_packages_b35",
        ],
        cwd=KAGGLE_DIR,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
