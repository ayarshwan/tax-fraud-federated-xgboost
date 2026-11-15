from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd

STATES = ["CA", "FL", "IL", "NY", "TX"]

def _stable_bucket(value, n: int) -> int:
    h = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % n

def assign_clients(df: pd.DataFrame, topology: str = "state5", offices_per_state: int = 5) -> pd.Series:
    if topology == "state5":
        return df["state"].astype(str)
    if topology == "office25_hash":
        buckets = df["tax_unit_id"].map(lambda x: _stable_bucket(x, offices_per_state))
        return df["state"].astype(str) + "_O" + buckets.astype(str)
    if topology == "office25_income":
        base = df.sort_values(["tax_unit_id", "tax_year"]).groupby("tax_unit_id", observed=True).first()
        # Observable, persistent baseline-income strata within state; used only as a stress partition.
        mapping = {}
        for state, g in base.groupby("state", observed=True):
            vals = pd.to_numeric(g["reported_adjusted_gross_income"], errors="coerce").fillna(0)
            try:
                bins = pd.qcut(vals.rank(method="first"), offices_per_state, labels=False)
            except ValueError:
                bins = pd.Series(np.arange(len(g)) % offices_per_state, index=g.index)
            for tid, b in bins.items():
                mapping[tid] = f"{state}_I{int(b)}"
        return df["tax_unit_id"].map(mapping)
    raise KeyError(topology)
