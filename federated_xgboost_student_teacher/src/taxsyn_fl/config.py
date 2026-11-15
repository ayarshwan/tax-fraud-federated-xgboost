"""Run configuration + release (data-contract) verification for CF-FSD runs.

The dataset release is chosen in the config, never hard-coded, and is verified against the
release's own ``manifest.json`` *before* any training starts.  A mismatch is a hard error.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

_TOP_KEYS = {
    "run_name", "tables", "release", "topology", "seed", "folds",
    "teacher", "student", "pseudo", "xgb_params", "runtime",
}


@dataclass
class ReleaseExpect:
    release_id: str | None = None
    tax_units: int | None = None
    rows: int | None = None
    states: list[str] | None = None
    years: list[int] | None = None


@dataclass
class RunConfig:
    run_name: str
    tables: str
    topology: str = "state5"
    seed: int = 20260819
    folds: int = 5
    teacher_rounds: int = 160
    teacher_pos_scale: float = 1.0
    student_rounds: int = 160
    alpha: float = 0.05
    ipw_clip_quantile: float = 0.975
    pseudo_clip_quantile: float = 0.975
    pseudo_normalize: bool = False
    xgb_params: dict = field(default_factory=dict)
    job_timeout: float = 900.0
    tls: dict | None = None
    release: ReleaseExpect = field(default_factory=ReleaseExpect)

    def to_json(self) -> dict:
        return asdict(self)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for req in ("run_name", "tables"):
        if req not in raw:
            raise ValueError(f"config missing required key '{req}'")
    t, s, p, rt = (raw.get(k) or {} for k in ("teacher", "student", "pseudo", "runtime"))
    cfg = RunConfig(
        run_name=str(raw["run_name"]),
        tables=os.path.expandvars(str(raw["tables"])),
        topology=str(raw.get("topology", "state5")),
        seed=int(raw.get("seed", 20260819)),
        folds=int(raw.get("folds", 5)),
        teacher_rounds=int(t.get("rounds", 160)),
        teacher_pos_scale=float(t.get("pos_scale", 1.0)),
        ipw_clip_quantile=float(t.get("ipw_clip_quantile", 0.975)),
        student_rounds=int(s.get("rounds", 160)),
        alpha=float(p.get("alpha", 0.05)),
        pseudo_clip_quantile=float(p.get("clip_q", 0.975)),
        pseudo_normalize=bool(p.get("normalize", False)),
        xgb_params=dict(raw.get("xgb_params") or {}),
        job_timeout=float(rt.get("job_timeout", 900)),
        tls=rt.get("tls"),
        release=ReleaseExpect(**(raw.get("release") or {})),
    )
    if "$" in cfg.tables or not cfg.tables:
        raise ValueError(f"config 'tables' is unresolved ({cfg.tables!r}); set the environment variable")
    if cfg.folds < 2:
        raise ValueError("folds must be >= 2")
    if cfg.topology not in {"state5", "office25_hash", "office25_income"}:
        raise ValueError(f"unknown topology {cfg.topology}")
    return cfg


def verify_release(tables_root: str | Path, expect: ReleaseExpect, panel_rows: int | None = None) -> dict:
    """Compare the release's ``manifest.json`` with the config's expectations (fail closed)."""
    root = Path(tables_root).resolve()
    mpath = root.parent / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"release manifest not found next to tables: {mpath}")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    actual = {
        "release_id": m.get("release_id"),
        "release_hash": m.get("release_hash"),
        "tax_units": m.get("tax_unit_count"),
        "states": sorted(m.get("states", [])),
        "years": list(m.get("years", [])),
        "validation_passed": bool(m.get("validation", {}).get("passed")),
        "authoritative_release": m.get("authoritative_release"),
        "rows": panel_rows,
    }
    problems = []
    if expect.release_id and actual["release_id"] != expect.release_id:
        problems.append(f"release_id {actual['release_id']} != expected {expect.release_id}")
    if expect.tax_units and actual["tax_units"] != expect.tax_units:
        problems.append(f"tax_units {actual['tax_units']} != {expect.tax_units}")
    if expect.states and actual["states"] != sorted(expect.states):
        problems.append(f"states {actual['states']} != {sorted(expect.states)}")
    if expect.years and actual["years"] != list(expect.years):
        problems.append(f"years {actual['years']} != {list(expect.years)}")
    if expect.rows and panel_rows is not None and panel_rows != expect.rows:
        problems.append(f"panel rows {panel_rows} != {expect.rows}")
    if not actual["validation_passed"]:
        problems.append("release manifest reports validation.passed = false")
    if problems:
        raise ValueError("release contract violated: " + "; ".join(problems))
    actual["manifest_path"] = str(mpath)
    return actual
