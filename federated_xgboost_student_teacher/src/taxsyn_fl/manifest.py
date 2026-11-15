"""Run provenance: environment, code version, and artifact checksums."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _git(cmd: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(  # noqa: S603
            ["git", *cmd], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def environment_record() -> dict:
    import numpy
    import pandas
    import xgboost

    here = Path(__file__).resolve().parent
    info = xgboost.build_info()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "xgboost": xgboost.__version__,
        "xgboost_USE_FEDERATED": bool(info.get("USE_FEDERATED", False)),
        "xgboost_USE_OPENMP": bool(info.get("USE_OPENMP", False)),
        "git_commit": _git(["rev-parse", "HEAD"], here),
        "git_dirty": bool(_git(["status", "--porcelain", "--", "."], here)),
    }


def write_manifest(out_dir: str | Path, payload: dict, artifacts: list[Path]) -> Path:
    out = Path(out_dir)
    record = dict(payload)
    record["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    record["artifacts"] = {
        str(Path(a).relative_to(out)).replace("\\", "/"): {
            "sha256": sha256_file(a),
            "bytes": Path(a).stat().st_size,
        }
        for a in artifacts
        if Path(a).exists()
    }
    path = out / "run_manifest.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path
