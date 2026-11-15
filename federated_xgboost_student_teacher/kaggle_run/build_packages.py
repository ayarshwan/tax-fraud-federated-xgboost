#!/usr/bin/env python3
"""Build private Kaggle code and Phase B1 data dataset directories."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
from pathlib import Path

CODE_ITEMS = ("src", "scripts", "configs", "tests", "tools", "kaggle_run", "pyproject.toml")
DATA_FILES = (
    "manifest.json",
    "dataset-release.v1.json",
    "tables/flat_features.parquet",
    "tables/labels_latent.parquet",
    "tables/labels_observed.parquet",
)
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", ".git", "results", "docs"}
EXCLUDED_GLOBS = ("*.pyc", "*.egg-info")
SECRET_GLOBS = ("kaggle.json", "*.key", "*.env")
SECRET_WORDS = ("secret", "credential", "private_key", "access_token")


def _secret_looking(path: Path) -> bool:
    name = path.name.lower()
    return any(fnmatch.fnmatch(name, pattern) for pattern in SECRET_GLOBS) or any(
        word in name for word in SECRET_WORDS
    ) or ".git" in {part.lower() for part in path.parts}


def _excluded(path: Path) -> bool:
    return any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in path.parts) or any(
        fnmatch.fnmatch(path.name, pattern) for pattern in EXCLUDED_GLOBS
    )


def _scan_secrets(paths: list[Path]) -> None:
    found = [str(path) for path in paths if path.exists() and _secret_looking(path)]
    if found:
        raise ValueError("refusing secret-looking filename(s): " + ", ".join(sorted(found)))


def _copyable_code_paths(fl_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for item in CODE_ITEMS:
        source = fl_dir / item
        if not source.exists():
            continue
        if source.is_file():
            paths.append(source)
            continue
        paths.extend(
            path
            for path in source.rglob("*")
            if not _excluded(path.relative_to(fl_dir))
        )
    return paths


def _ignore(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if _excluded(Path(name))}


def _metadata(title: str, identifier: str) -> dict:
    return {"title": title, "id": identifier, "licenses": [{"name": "other"}], "isPrivate": True}


def _tree_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _file_count(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file())


def build_packages(fl_dir: Path, release_shard: Path, out: Path, user: str) -> tuple[Path, Path]:
    """Copy the allowlisted code and the explicitly supplied release shard."""
    fl_dir = fl_dir.resolve()
    release_shard = release_shard.resolve()
    if release_shard.name != "shard=000" or release_shard.parent.name != "taxsyn_release_v21":
        raise ValueError("--release-shard must be taxsyn_release_v21/shard=000")
    required_data = [release_shard / item for item in DATA_FILES]
    missing_data = [str(path) for path in required_data if not path.is_file()]
    if missing_data or not (fl_dir / "pyproject.toml").is_file():
        missing = missing_data or [str(fl_dir / "pyproject.toml")]
        raise FileNotFoundError("missing package input(s): " + ", ".join(missing))
    _scan_secrets(_copyable_code_paths(fl_dir) + required_data)
    code_out, data_out = out / "code", out / "data"
    if code_out.exists() or data_out.exists():
        raise FileExistsError("output code/data directory already exists")
    code_out.mkdir(parents=True)
    data_out.mkdir(parents=True)
    for item in CODE_ITEMS:
        source = fl_dir / item
        if not source.exists():
            continue
        target = code_out / item
        if source.is_dir():
            shutil.copytree(source, target, ignore=_ignore)
        else:
            shutil.copy2(source, target)
    shard_out = data_out / "taxsyn_release_v21" / "shard=000"
    for relative in DATA_FILES:
        target = shard_out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(release_shard / relative, target)
    checksum_lines = []
    for relative in sorted(DATA_FILES):
        copied = shard_out / relative
        digest = hashlib.sha256(copied.read_bytes()).hexdigest()
        checksum_path = f"taxsyn_release_v21/shard=000/{Path(relative).as_posix()}"
        checksum_lines.append(f"{digest} *./{checksum_path}")
    (data_out / "DATA_SHA256.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    (code_out / "dataset-metadata.json").write_text(
        json.dumps(
            _metadata(
                "tax-fraud-cf-fsd-phase-b1-code",
                f"{user}/tax-fraud-cf-fsd-phase-b1-code",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    (data_out / "dataset-metadata.json").write_text(
        json.dumps(_metadata("tax-fraud-v21-phase-b1-data", f"{user}/tax-fraud-v21-phase-b1-data"), indent=2),
        encoding="utf-8",
    )
    print(f"code: {_tree_size(code_out)} bytes")
    print(f"data: {_tree_size(data_out)} bytes")
    print(f"files: code={_file_count(code_out)}, data={_file_count(data_out)}")
    return code_out, data_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fl-dir", required=True, type=Path)
    parser.add_argument("--release-shard", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--user", required=True)
    args = parser.parse_args()
    build_packages(args.fl_dir, args.release_shard, args.out, args.user)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
