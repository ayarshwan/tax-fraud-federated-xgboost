#!/usr/bin/env python3
"""Build the private, code-only Kaggle dataset for Phase B2."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


CODE_ITEMS = (
    "src",
    "scripts",
    "configs",
    "tests",
    "tools",
    "kaggle_run",
    "phase_b2_direct_fedxgb",
    "pyproject.toml",
)
EXCLUDED_DIRS = {
    "__pycache__",
    ".pytest_cache",
    "results",
    "docs",
    "upstream",
    "provenance",
    "output",
    "outputs",
    "dist",
    "build",
}
GENERATED_FILES = {"CODE_SHA256.txt", "CODE_IDENTITY.json", "dataset-metadata.json"}


def _load_b1_builder(fl_dir: Path):
    path = fl_dir / "kaggle_run" / "build_packages.py"
    if not path.is_file():
        raise FileNotFoundError(f"frozen B1 package builder not found: {path}")
    spec = importlib.util.spec_from_file_location("_phase_b1_build_packages", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen B1 package builder: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_local_output_dir(name: str) -> bool:
    lowered = name.lower()
    return lowered in EXCLUDED_DIRS or lowered.startswith(("b1_", "b2_", "run_"))


def _excluded(relative: Path, b1, *, is_dir: bool) -> bool:
    directory_parts = relative.parts if is_dir else relative.parts[:-1]
    return b1._excluded(relative) or any(
        _is_local_output_dir(part) for part in directory_parts
    )


def _candidate_paths(fl_dir: Path) -> list[Path]:
    found: list[Path] = []
    for item in CODE_ITEMS:
        source = fl_dir / item
        if not source.exists():
            continue
        found.append(source)
        if source.is_dir():
            found.extend(source.rglob("*"))
    return found


def _git_value(fl_dir: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=fl_dir, text=True, capture_output=True, check=False
        )
    except OSError:
        return None
    if result.returncode:
        return None
    return result.stdout.strip() or None


def _git_dirty(fl_dir: Path) -> bool:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=fl_dir,
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return True
    return result.returncode != 0 or bool(result.stdout.strip())


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _copy_tree(
    source: Path, target: Path, fl_dir: Path, output_root: Path, b1
) -> None:
    for path in source.rglob("*"):
        if _inside(path, output_root):
            continue
        relative_to_fl = path.relative_to(fl_dir)
        if _excluded(relative_to_fl, b1, is_dir=path.is_dir()):
            continue
        destination = target / path.relative_to(source)
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


def _manifest_entries(code_out: Path) -> list[tuple[str, str]]:
    entries = []
    for path in code_out.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(code_out).as_posix()
        if relative in GENERATED_FILES:
            continue
        entries.append((relative, hashlib.sha256(path.read_bytes()).hexdigest()))
    return sorted(entries)


def build_package(fl_dir: Path, out: Path, user: str) -> Path:
    fl_dir = fl_dir.resolve()
    output_root = out.resolve()
    if output_root == fl_dir:
        raise ValueError("--out must not be the source fl directory")
    if not (fl_dir / "pyproject.toml").is_file():
        raise FileNotFoundError(f"missing package input: {fl_dir / 'pyproject.toml'}")
    b1 = _load_b1_builder(fl_dir)
    candidates = [path for path in _candidate_paths(fl_dir) if not _inside(path, output_root)]
    secret_paths = [path for path in candidates if b1._secret_looking(path.relative_to(fl_dir))]
    b1._scan_secrets(secret_paths)
    git_commit = _git_value(fl_dir, "rev-parse", "HEAD")
    git_branch = _git_value(fl_dir, "rev-parse", "--abbrev-ref", "HEAD")
    git_dirty = _git_dirty(fl_dir)

    code_out = output_root / "code"
    if code_out.exists():
        raise FileExistsError(f"output code directory already exists: {code_out}")
    code_out.mkdir(parents=True)
    for item in CODE_ITEMS:
        source = fl_dir / item
        if not source.exists():
            continue
        target = code_out / item
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            _copy_tree(source, target, fl_dir, output_root, b1)
        else:
            shutil.copy2(source, target)

    entries = _manifest_entries(code_out)
    manifest_text = "".join(f"{digest} *./{name}\n" for name, digest in entries)
    checksum_path = code_out / "CODE_SHA256.txt"
    checksum_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    checksum_digest = hashlib.sha256(checksum_path.read_bytes()).hexdigest()
    identity = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "file_count": len(entries),
        "code_sha256_digest": checksum_digest,
    }
    (code_out / "CODE_IDENTITY.json").write_text(
        json.dumps(identity, indent=2), encoding="utf-8"
    )
    metadata = {
        "title": "tax-fraud-direct-phase-b2-code",
        "id": f"{user}/tax-fraud-direct-phase-b2-code",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (code_out / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    byte_size = sum(path.stat().st_size for path in code_out.rglob("*") if path.is_file())
    print(f"files: {len(entries)}")
    print(f"bytes: {byte_size}")
    return code_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fl-dir", default="fl", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--user", required=True)
    args = parser.parse_args(argv)
    build_package(args.fl_dir, args.out, args.user)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
