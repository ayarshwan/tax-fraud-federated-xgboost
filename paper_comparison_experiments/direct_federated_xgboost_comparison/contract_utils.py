"""Stable hashes used by the Phase B2 direct-run data contract."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import pandas as pd


def feature_names_sha256(feature_names: Iterable[str]) -> str:
    """Hash ordered feature names, separated by newlines (without a trailing newline)."""
    payload = "\n".join(str(name) for name in feature_names)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def key_sha256(frame: pd.DataFrame) -> str:
    """Hash ordered ``tax_unit_id|tax_year\n`` records from *frame*."""
    missing = {"tax_unit_id", "tax_year"} - set(frame.columns)
    if missing:
        raise ValueError(f"key frame is missing columns: {sorted(missing)}")
    lines = (
        frame["tax_unit_id"].astype(str)
        + "|"
        + frame["tax_year"].astype(str)
        + "\n"
    )
    return hashlib.sha256("".join(lines.tolist()).encode("utf-8")).hexdigest()
