from __future__ import annotations
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np

KEY = ["tax_unit_id", "tax_year"]

def extract_dataset(dataset_zip: str | Path, out_dir: str | Path) -> Path:
    dataset_zip, out_dir = Path(dataset_zip), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dataset_zip) as zf:
        zf.extractall(out_dir)
    roots = list(out_dir.glob("*/tables/flat_features.parquet"))
    if not roots:
        raise FileNotFoundError("Could not find */tables/flat_features.parquet after extraction")
    return roots[0].parent

def resolve_tables_root(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    candidates = [p, p / "tables"]
    if p.suffix == ".zip":
        raise ValueError("Pass an extracted tables directory; use scripts/00_extract_data.py for a zip.")
    for c in candidates:
        if (c / "flat_features.parquet").exists():
            return c
    for c in p.glob("*/tables"):
        if (c / "flat_features.parquet").exists():
            return c
    raise FileNotFoundError(f"No TaxSyn tables found under {p}")

def read_table(root: str | Path, name: str, columns=None) -> pd.DataFrame:
    root = resolve_tables_root(root)
    try:
        return pd.read_parquet(root / f"{name}.parquet", columns=columns, engine="pyarrow")
    except ImportError as e:
        raise RuntimeError("Install pyarrow (release used pyarrow 21.0.0).") from e

def load_panel(root: str | Path) -> pd.DataFrame:
    x = read_table(root, "flat_features")
    latent = read_table(root, "labels_latent")
    obs = read_table(root, "labels_observed")
    df = x.merge(latent, on=KEY, how="inner", validate="one_to_one")
    df = df.merge(obs, on=KEY, how="left", validate="one_to_one", suffixes=("", "__obs"))
    df["latent_positive_gap"] = (pd.to_numeric(df["true_tax_gap_amount"], errors="coerce").fillna(0) > 0).astype("int8")
    df["observed_positive_gap"] = (pd.to_numeric(df["observed_tax_gap_amount"], errors="coerce").fillna(0) > 0).astype("int8")
    df["observed_issue"] = pd.to_numeric(df["observed_issue_detected"], errors="coerce").fillna(0).astype("int8")
    df["audit_selected"] = pd.to_numeric(df["audit_selected"], errors="coerce").fillna(0).astype("int8")
    return df

def prospective_masks(df: pd.DataFrame):
    y = df["tax_year"].astype(int)
    return {
        "train": y.between(2019, 2022),
        "validation": y.eq(2023),
        "test": y.between(2024, 2025),
    }

def operational_audit_mask(df: pd.DataFrame) -> pd.Series:
    sel = df["audit_selected"].astype(bool)
    if "selection_channel" not in df:
        return sel
    ch = df["selection_channel"].fillna("").astype(str).str.lower()
    # Conservative default: research/random channels are excluded from operational training.
    return sel & ~ch.str.contains("research|random")

def clipped_ipw(df: pd.DataFrame, q: float = 0.975, eps: float = 1e-6) -> np.ndarray:
    pi = pd.to_numeric(df["operational_selection_probability"], errors="coerce").fillna(0).to_numpy(float)
    w = 1.0 / np.clip(pi, eps, 1.0)
    finite = np.isfinite(w)
    cap = np.quantile(w[finite], q) if finite.any() else 1.0
    return np.minimum(w, cap)
