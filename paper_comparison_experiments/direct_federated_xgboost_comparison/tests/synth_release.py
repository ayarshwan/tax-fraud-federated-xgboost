"""Self-contained synthetic TaxSyn release and test-only pooled trainer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from taxsyn_fl.fed_runtime import JobInfo
from taxsyn_fl.features import FULL54


STATES = ["CA", "FL", "IL", "NY", "TX"]
YEARS = list(range(2019, 2026))


def make_release(root: Path, n_units: int = 1500, seed: int = 0) -> Path:
    """Copy of the frozen Phase B1 e2e fixture's synthetic-release logic."""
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


def pooled_trainer(calls: list):
    """TEST DOUBLE only: pooled XGBoost standing in for one federated job."""
    def fake(client_arrays, params, rounds, out_model, tls=None, timeout=300, log_dir=None):
        features = np.vstack([client[0] for client in client_arrays])
        labels = np.concatenate([client[1] for client in client_arrays])
        weights = (
            None
            if client_arrays[0][2] is None
            else np.concatenate([client[2] for client in client_arrays])
        )
        effective_params = {**params, "nthread": 1}
        booster = xgb.train(
            effective_params,
            xgb.DMatrix(features, label=labels, weight=weights),
            num_boost_round=rounds,
        )
        Path(out_model).parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(out_model))
        calls.append(
            {
                "clients": len(client_arrays),
                "rows": len(labels),
                "params": dict(params),
                "rounds": rounds,
            }
        )
        return booster, JobInfo(
            job_id="test-double",
            port=0,
            world=len(client_arrays),
            started_utc="-",
            status="ok",
        )

    return fake
