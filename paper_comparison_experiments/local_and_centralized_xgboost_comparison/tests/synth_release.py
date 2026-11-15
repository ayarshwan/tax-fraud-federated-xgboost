"""Self-contained synthetic TaxSyn release for Phase B3 tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from taxsyn_fl.features import FULL54


STATES = ["CA", "FL", "IL", "NY", "TX"]
YEARS = list(range(2019, 2026))


def make_release(root: Path, n_units: int = 1500, seed: int = 0) -> Path:
    """Copy of the frozen Phase B2 synthetic-release builder, without an FL test double."""
    rng = np.random.default_rng(seed)
    shard = root / "shard=000"
    tables = shard / "tables"
    tables.mkdir(parents=True)
    unit = np.repeat([f"T{i:05d}" for i in range(n_units)], len(YEARS))
    year = np.tile(YEARS, n_units)
    state = np.repeat(rng.choice(STATES, n_units), len(YEARS))
    n = len(unit)
    flat = {"tax_unit_id": unit, "tax_year": year, "panel_weight": rng.uniform(0.5, 2.0, n)}
    for column in FULL54:
        if column not in flat:
            flat[column] = rng.normal(size=n)
    flat["state"] = state
    flat["filing_status"] = rng.choice(["single", "joint"], n)
    flat["reported_filing_status"] = rng.choice(["single", "joint"], n)
    flat = pd.DataFrame(flat)
    risk = 1 / (1 + np.exp(-(1.5 * flat["reported_wages"].to_numpy() - 3.2)))
    gap_positive = rng.random(n) < risk
    latent = pd.DataFrame(
        {
            "tax_unit_id": unit,
            "tax_year": year,
            "true_tax_gap_amount": np.where(gap_positive, rng.uniform(100, 1000, n), 0.0),
        }
    )
    probability = np.clip(0.02 + 0.3 * risk, 0, 1)
    selected = rng.random(n) < probability
    observed = pd.DataFrame(
        {
            "tax_unit_id": unit,
            "tax_year": year,
            "audit_selected": selected,
            "selection_channel": np.where(selected, "operational_risk", "not_selected"),
            "operational_selection_probability": probability,
            "observed_tax_gap_amount": np.where(
                selected & gap_positive, latent["true_tax_gap_amount"], np.nan
            ),
            "observed_issue_detected": np.where(selected & gap_positive, "true", None),
        }
    )
    flat.to_parquet(tables / "flat_features.parquet")
    latent.to_parquet(tables / "labels_latent.parquet")
    observed.to_parquet(tables / "labels_observed.parquet")
    (shard / "manifest.json").write_text(
        json.dumps(
            {
                "release_id": "release_synthetic_test",
                "release_hash": "h",
                "tax_unit_count": n_units,
                "states": STATES,
                "years": YEARS,
                "authoritative_release": False,
                "validation": {"passed": True},
            }
        ),
        encoding="utf-8",
    )
    return tables
