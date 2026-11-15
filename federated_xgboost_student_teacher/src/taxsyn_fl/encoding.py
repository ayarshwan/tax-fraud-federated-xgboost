from __future__ import annotations
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype


def _is_categorical(series: pd.Series) -> bool:
    """Recognize object, pandas string (including Pandas 3 ``str``), and category dtypes."""
    return (
        is_object_dtype(series.dtype)
        or is_string_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )

def fit_category_maps(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, int]]:
    maps = {}
    for c in cols:
        if _is_categorical(df[c]):
            vals = sorted(df[c].fillna("__MISSING__").astype(str).unique().tolist())
            maps[c] = {v: i for i, v in enumerate(vals)}
    return maps

def encode_frame(df: pd.DataFrame, cols: list[str], maps=None):
    maps = maps or fit_category_maps(df, cols)
    X = np.empty((len(df), len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        if c in maps:
            X[:, j] = df[c].fillna("__MISSING__").astype(str).map(maps[c]).fillna(-1).to_numpy(np.float32)
        else:
            X[:, j] = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(np.float32)
    return X, maps
