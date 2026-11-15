"""Strict configuration loader for the Phase B3.5 multi-seed experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


ORIGINAL_SEED = 20260819
ALLOWED_METHODS = {"direct", "cf_fsd", "local_central"}
_TOP_KEYS = {"seeds", "fold_seed", "methods", "configs"}


@dataclass(frozen=True)
class B35Config:
    seeds: list[int]
    fold_seed: int
    methods: list[str]
    configs: dict[str, Path]


def _strict_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def load_b35_config(path: str | Path) -> B35Config:
    """Load B3.5 YAML, resolving method configs relative to the ``fl`` root."""
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("B3.5 config must be a YAML mapping")
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise ValueError(f"unknown B3.5 config keys: {sorted(unknown)}")
    missing = _TOP_KEYS - set(raw)
    if missing:
        raise ValueError(f"B3.5 config missing required keys: {sorted(missing)}")

    if not isinstance(raw["seeds"], list) or not raw["seeds"]:
        raise ValueError("seeds must be a non-empty list")
    seeds = [_strict_int(value, "seed") for value in raw["seeds"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if ORIGINAL_SEED not in seeds:
        raise ValueError(f"seeds must include the original seed {ORIGINAL_SEED}")

    fold_seed = _strict_int(raw["fold_seed"], "fold_seed")
    if fold_seed != ORIGINAL_SEED:
        raise ValueError(f"fold_seed must equal {ORIGINAL_SEED}")

    methods_raw = raw["methods"]
    if not isinstance(methods_raw, list) or not methods_raw:
        raise ValueError("methods must be a non-empty list")
    if any(not isinstance(method, str) for method in methods_raw):
        raise ValueError("methods must contain only strings")
    methods = list(methods_raw)
    if len(set(methods)) != len(methods):
        raise ValueError("methods must be unique")
    invalid = set(methods) - ALLOWED_METHODS
    if invalid:
        raise ValueError(f"unknown methods: {sorted(invalid)}")

    configs_raw = raw["configs"]
    if not isinstance(configs_raw, dict):
        raise ValueError("configs must be a mapping")
    unknown_configs = set(configs_raw) - ALLOWED_METHODS
    if unknown_configs:
        raise ValueError(f"unknown config methods: {sorted(unknown_configs)}")
    missing_configs = set(methods) - set(configs_raw)
    if missing_configs:
        raise ValueError(f"missing method configs: {sorted(missing_configs)}")
    fl_root = Path(__file__).resolve().parent.parent
    configs: dict[str, Path] = {}
    for method, value in configs_raw.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"config path for {method} must be a non-empty string")
        candidate = Path(value)
        configs[method] = (fl_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    return B35Config(seeds=seeds, fold_seed=fold_seed, methods=methods, configs=configs)
