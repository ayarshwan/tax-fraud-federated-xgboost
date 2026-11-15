from __future__ import annotations
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype


def _is_categorical(series: pd.Series) -> bool:
    return (
        is_object_dtype(series.dtype)
        or is_string_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )

def add_causal_history(df: pd.DataFrame, feature_cols: list[str], delta_cols: list[str], lag: int = 1):
    out = df.sort_values(["tax_unit_id", "tax_year"], kind="mergesort").reset_index(drop=True).copy()
    grp = out.groupby("tax_unit_id", sort=False, observed=True)
    lag_cols, delta_new = [], []
    for col in feature_cols:
        new = f"{col}__lag{lag}"
        out[new] = grp[col].shift(lag)
        lag_cols.append(new)
    for col in delta_cols:
        if col not in feature_cols:
            continue
        new = f"{col}__delta{lag}"
        out[new] = pd.to_numeric(out[col], errors="coerce") - pd.to_numeric(out[f"{col}__lag{lag}"], errors="coerce")
        delta_new.append(new)
    out["history_length"] = grp.cumcount().clip(upper=lag).astype(np.int8)
    for col in lag_cols:
        base = col.rsplit("__lag", 1)[0]
        if _is_categorical(out[base]):
            out[col] = out[col].astype("object").where(out[col].notna(), "__NO_HISTORY__")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)
    if delta_new:
        out[delta_new] = out[delta_new].fillna(0)
    return out, feature_cols + lag_cols + delta_new + ["history_length"]
