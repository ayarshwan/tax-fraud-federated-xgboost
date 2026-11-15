from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from kaggle_run import build_packages, make_kernel, run_phase_b1


def _fake_input(root: Path) -> tuple[Path, Path, Path]:
    code = root / "code-dataset"
    package = code / "src" / "taxsyn_fl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    data = root / "data-dataset"
    table = data / "taxsyn_release_v21" / "shard=000" / "tables" / "flat_features.parquet"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"flat")
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    (data / "DATA_SHA256.txt").write_text(
        f"{digest} *./taxsyn_release_v21/shard=000/tables/flat_features.parquet\n",
        encoding="utf-8",
    )
    return code, data, table


def test_input_discovery_and_checksums(tmp_path: Path) -> None:
    expected_code, expected_data, table = _fake_input(tmp_path)
    code, data = run_phase_b1.discover_inputs(tmp_path)
    assert code == expected_code
    assert data == expected_data
    assert run_phase_b1.verify_data_checksums(data)["status"] == "PASS"
    table.write_bytes(b"tampered")
    report = run_phase_b1.verify_data_checksums(data)
    assert report["status"] == "FAIL"
    assert report["files"][0]["status"] == "MISMATCH"


def test_input_discovery_extracts_zipped_code_and_data(tmp_path: Path) -> None:
    source = tmp_path / "source"
    code, data, _ = _fake_input(source)
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    with zipfile.ZipFile(input_dir / "code.zip", "w") as archive:
        for path in code.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(code))
    with zipfile.ZipFile(input_dir / "data.zip", "w") as archive:
        for path in data.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(data))

    extract_dir = tmp_path / "extracted"
    found_code, found_data = run_phase_b1.discover_inputs(
        input_dir, extract_dir=extract_dir
    )
    assert found_code.is_relative_to(extract_dir)
    assert found_data.is_relative_to(extract_dir)


def test_input_discovery_rejects_zip_path_traversal(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    with zipfile.ZipFile(input_dir / "malicious.zip", "w") as archive:
        archive.writestr("../evil.txt", "evil")

    with pytest.raises(RuntimeError, match="escapes extraction directory"):
        run_phase_b1.discover_inputs(input_dir, extract_dir=tmp_path / "extracted")
    assert not (tmp_path / "evil.txt").exists()


def test_checksum_rejects_escape(tmp_path: Path) -> None:
    manifest = tmp_path / "DATA_SHA256.txt"
    manifest.write_text(
        f"{'0' * 64} *./taxsyn_release_v21/shard=000/../../../../outside\n", encoding="utf-8"
    )
    report = run_phase_b1.verify_data_checksums(tmp_path)
    assert report["status"] == "FAIL"
    assert "escapes data root" in report["errors"][0]


def test_make_kernel_rendering_is_idempotent_and_private(tmp_path: Path) -> None:
    stages = ["env", "tests", "data"]
    source = Path(make_kernel.__file__).with_name("run_phase_b1.py").read_text(encoding="utf-8")
    once = make_kernel.render_script(source, "trial_7", stages)
    twice = make_kernel.render_script(once, "trial_7", stages)
    assert once == twice
    ast.parse(once)
    make_kernel.build_kernel("safe-user", "trial_7", tmp_path, stages)
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is True
    assert metadata["enable_gpu"] is False
    assert "safe-user" in metadata["id"]
    assert "kaggle.json" not in json.dumps(metadata).lower()


def _fake_packages(root: Path) -> tuple[Path, Path]:
    fl_dir = root / "fake-fl"
    for directory in ("src", "scripts", "configs", "tests", "tools", "kaggle_run"):
        (fl_dir / directory).mkdir(parents=True, exist_ok=True)
        (fl_dir / directory / "keep.txt").write_text(directory, encoding="utf-8")
    (fl_dir / "src" / "__pycache__").mkdir()
    (fl_dir / "src" / "__pycache__" / "no.pyc").write_bytes(b"compiled")
    (fl_dir / "tests" / ".pytest_cache").mkdir()
    (fl_dir / "tests" / ".pytest_cache" / "no.txt").write_text("cache", encoding="utf-8")
    (fl_dir / "pyproject.toml").write_text("[project]\nname='fake'\n", encoding="utf-8")
    shard = root / "data-source" / "taxsyn_release_v21" / "shard=000"
    (shard / "tables").mkdir(parents=True)
    for relative in build_packages.DATA_FILES:
        path = shard / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
    return fl_dir, shard


def test_build_packages_allowlist_exclusions_and_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fl_dir, shard = _fake_packages(tmp_path)
    code, data = build_packages.build_packages(fl_dir, shard, tmp_path / "built", "owner")
    assert not (code / "src" / "__pycache__").exists()
    assert not (code / "tests" / ".pytest_cache").exists()
    assert (data / "taxsyn_release_v21" / "shard=000" / "manifest.json").is_file()
    for directory, identifier in (
        (code, "owner/tax-fraud-cf-fsd-phase-b1-code"),
        (data, "owner/tax-fraud-v21-phase-b1-data"),
    ):
        metadata = json.loads((directory / "dataset-metadata.json").read_text(encoding="utf-8"))
        assert metadata["id"] == identifier
        assert metadata["isPrivate"] is True
    assert capsys.readouterr().out.splitlines()[-1] == "files: code=8, data=7"


def test_build_packages_generates_verifiable_checksums(tmp_path: Path) -> None:
    fl_dir, shard = _fake_packages(tmp_path)
    _, data = build_packages.build_packages(fl_dir, shard, tmp_path / "built", "owner")

    assert run_phase_b1.verify_data_checksums(data)["status"] == "PASS"
    copied = data / "taxsyn_release_v21" / "shard=000" / build_packages.DATA_FILES[0]
    copied.write_bytes(copied.read_bytes() + b"tampered")
    assert run_phase_b1.verify_data_checksums(data)["status"] == "FAIL"


def test_build_packages_scans_only_files_that_will_be_copied(tmp_path: Path) -> None:
    fl_dir, shard = _fake_packages(tmp_path)
    excluded_secret = fl_dir / "results" / "kaggle.json"
    excluded_secret.parent.mkdir()
    excluded_secret.write_text("not-a-real-secret", encoding="utf-8")

    code, _ = build_packages.build_packages(fl_dir, shard, tmp_path / "built", "owner")
    assert not (code / "results" / "kaggle.json").exists()

    (fl_dir / "src" / "kaggle.json").write_text("not-a-real-secret", encoding="utf-8")
    with pytest.raises(ValueError, match="secret-looking"):
        build_packages.build_packages(fl_dir, shard, tmp_path / "second-build", "owner")


@pytest.mark.parametrize("filename", ["kaggle.json", "signing.key", "local.env", "access_token.txt"])
def test_build_packages_refuses_secret_filenames(tmp_path: Path, filename: str) -> None:
    fl_dir, shard = _fake_packages(tmp_path)
    (fl_dir / "src" / filename).write_text("not-a-real-secret", encoding="utf-8")
    with pytest.raises(ValueError, match="secret-looking"):
        build_packages.build_packages(fl_dir, shard, tmp_path / "built", "owner")


def test_smoke_failure_skips_later_stages(tmp_path: Path) -> None:
    called = []

    def runner(stage, _context, _log, _timeout):
        called.append(stage)
        return stage != "smoke", stage

    stages = ["env", "tests", "data", "smoke", "stress", "hang", "full"]
    records, exit_code = run_phase_b1.orchestrate(stages, tmp_path, {"out": tmp_path}, runner)
    assert exit_code == 1
    assert called == ["env", "tests", "data", "smoke"]
    assert [item["status"] for item in records[-3:]] == ["SKIPPED", "SKIPPED", "SKIPPED"]


def test_hang_failure_is_informational_and_full_runs(tmp_path: Path) -> None:
    called = []

    def runner(stage, _context, _log, _timeout):
        called.append(stage)
        return stage != "hang", stage

    records, exit_code = run_phase_b1.orchestrate(
        ["env", "hang", "full"], tmp_path, {"out": tmp_path}, runner
    )
    assert exit_code == 0
    assert called == ["env", "hang", "full"]
    assert [item["status"] for item in records] == ["PASS", "FAIL", "PASS"]


@pytest.mark.parametrize("script", ["federated_checks.py", "hang_check.py"])
def test_federated_tools_import_and_help(script: str) -> None:
    path = Path(run_phase_b1.__file__).with_name(script)
    result = subprocess.run(
        [sys.executable, str(path), "--help"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()
