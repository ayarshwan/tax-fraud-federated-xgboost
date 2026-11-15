"""Configuration for the Phase B2 Direct federated-XGBoost runner."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from taxsyn_fl.config import ReleaseExpect


_TOP_KEYS = {
    "run_name", "tables", "release", "topology", "seed", "rounds", "pos_scale",
    "ipw_clip_quantile", "xgb_params", "runtime", "contract",
}


@dataclass
class DirectConfig:
    run_name: str
    tables: str
    topology: str = "state5"
    seed: int = 20260819
    rounds: int = 160
    pos_scale: float = 1.0
    ipw_clip_quantile: float = 0.975
    xgb_params: dict = field(default_factory=dict)
    job_timeout: float = 900.0
    tls: dict | None = None
    release: ReleaseExpect = field(default_factory=ReleaseExpect)
    contract: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.topology != "state5":
            raise ValueError(f"Direct B2 supports only topology 'state5', got {self.topology!r}")

    def to_json(self) -> dict:
        return asdict(self)

    def sha256(self) -> str:
        payload = json.dumps(self.to_json(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_direct_config(path: str | Path) -> DirectConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("direct config must be a YAML mapping")
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for required in ("run_name", "tables"):
        if required not in raw:
            raise ValueError(f"config missing required key '{required}'")
    runtime = raw.get("runtime") or {}
    tables = os.path.expandvars(str(raw["tables"]))
    if "$" in tables or not tables:
        raise ValueError(f"config 'tables' is unresolved ({tables!r}); set the environment variable")
    return DirectConfig(
        run_name=str(raw["run_name"]),
        tables=tables,
        topology=str(raw.get("topology", "state5")),
        seed=int(raw.get("seed", 20260819)),
        rounds=int(raw.get("rounds", 160)),
        pos_scale=float(raw.get("pos_scale", 1.0)),
        ipw_clip_quantile=float(raw.get("ipw_clip_quantile", 0.975)),
        xgb_params=dict(raw.get("xgb_params") or {}),
        job_timeout=float(runtime.get("job_timeout", 900.0)),
        tls=runtime.get("tls"),
        release=ReleaseExpect(**(raw.get("release") or {})),
        contract=dict(raw.get("contract") or {}),
    )
