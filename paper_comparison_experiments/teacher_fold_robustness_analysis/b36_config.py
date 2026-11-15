"""Strict configuration loader for the Phase B3.6 fold-seed experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


ORIGINAL_SEED = 20260819
FOLD_COUNT = 5
METHOD = "cf_fsd"
_TOP_KEYS = {"fold_seeds", "training_seed", "n_folds", "method", "config"}


@dataclass(frozen=True)
class B36Config:
    fold_seeds: list[int]
    training_seed: int
    n_folds: int
    method: str
    config: Path


def _strict_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def load_b36_config(path: str | Path) -> B36Config:
    """Load B3.6 YAML, resolving the frozen B1 config relative to ``fl``."""
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("B3.6 config must be a YAML mapping")
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise ValueError(f"unknown B3.6 config keys: {sorted(unknown)}")
    missing = _TOP_KEYS - set(raw)
    if missing:
        raise ValueError(f"B3.6 config missing required keys: {sorted(missing)}")

    if not isinstance(raw["fold_seeds"], list):
        raise ValueError("fold_seeds must be a list")
    fold_seeds = [_strict_int(value, "fold_seed") for value in raw["fold_seeds"]]
    if len(fold_seeds) != FOLD_COUNT:
        raise ValueError(f"fold_seeds must contain exactly {FOLD_COUNT} seeds")
    if len(set(fold_seeds)) != len(fold_seeds):
        raise ValueError("fold_seeds must be distinct")
    if ORIGINAL_SEED not in fold_seeds:
        raise ValueError(f"fold_seeds must include the original seed {ORIGINAL_SEED}")

    training_seed = _strict_int(raw["training_seed"], "training_seed")
    if training_seed != ORIGINAL_SEED:
        raise ValueError(f"training_seed must equal {ORIGINAL_SEED}")

    n_folds = _strict_int(raw["n_folds"], "n_folds")
    if n_folds != FOLD_COUNT:
        raise ValueError(f"n_folds must equal {FOLD_COUNT}")

    method = raw["method"]
    if method != METHOD:
        raise ValueError(f"method must equal {METHOD!r}")

    config_value = raw["config"]
    if not isinstance(config_value, str) or not config_value:
        raise ValueError("config must be a non-empty path string")
    config = Path(config_value)
    if not config.is_absolute():
        config = Path(__file__).resolve().parent.parent / config

    return B36Config(
        fold_seeds=fold_seeds,
        training_seed=training_seed,
        n_folds=n_folds,
        method=method,
        config=config.resolve(),
    )
