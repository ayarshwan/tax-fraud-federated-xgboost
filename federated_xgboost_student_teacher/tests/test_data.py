from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from taxsyn_fl.data import (
    clipped_ipw,
    extract_dataset,
    load_panel,
    operational_audit_mask,
    prospective_masks,
    resolve_tables_root,
)


def _write_tiny_tables(root: Path) -> Path:
    tables = root / "tables"
    tables.mkdir(parents=True)
    x = pd.DataFrame(
        {
            "tax_unit_id": ["T0", "T0", "T1", "T1"],
            "tax_year": [2019, 2020, 2019, 2020],
            "reported_wages": [10.0, 20.0, 0.0, 0.0],
        }
    )
    latent = pd.DataFrame(
        {
            "tax_unit_id": ["T0", "T0", "T1", "T1"],
            "tax_year": [2019, 2020, 2019, 2020],
            "true_tax_gap_amount": [0.0, 500.0, 0.0, 0.0],
        }
    )
    obs = pd.DataFrame(
        {
            "tax_unit_id": ["T0", "T0", "T1", "T1"],
            "tax_year": [2019, 2020, 2019, 2020],
            "audit_selected": [False, True, False, False],
            "selection_channel": ["not_selected", "risk_model", "not_selected", "not_selected"],
            "operational_selection_probability": [0.01, 0.02, 0.01, 0.01],
            "observed_tax_gap_amount": [np.nan, 500.0, np.nan, np.nan],
            "observed_issue_detected": [None, "true", None, None],
        }
    )
    x.to_parquet(tables / "flat_features.parquet")
    latent.to_parquet(tables / "labels_latent.parquet")
    obs.to_parquet(tables / "labels_observed.parquet")
    return tables


def test_resolve_tables_root_finds_flat_features(tmp_path: Path):
    tables = _write_tiny_tables(tmp_path)
    assert resolve_tables_root(tables) == tables.resolve()
    # also resolves when pointed at the parent directory that contains tables/
    assert resolve_tables_root(tmp_path) == tables.resolve()


def test_resolve_tables_root_rejects_zip_path(tmp_path: Path):
    with pytest.raises(ValueError):
        resolve_tables_root(tmp_path / "shard.zip")


def test_load_panel_joins_and_derives_binary_targets(tmp_path: Path):
    tables = _write_tiny_tables(tmp_path)
    df = load_panel(tables)
    assert len(df) == 4
    row = df[(df.tax_unit_id == "T0") & (df.tax_year == 2020)].iloc[0]
    assert row["latent_positive_gap"] == 1
    assert row["observed_positive_gap"] == 1
    assert row["audit_selected"] == 1
    other = df[(df.tax_unit_id == "T1") & (df.tax_year == 2019)].iloc[0]
    assert other["latent_positive_gap"] == 0
    assert other["observed_positive_gap"] == 0


def test_prospective_masks_are_disjoint_and_cover_the_configured_years():
    df = pd.DataFrame({"tax_year": [2019, 2022, 2023, 2024, 2025, 2026]})
    m = prospective_masks(df)
    assert m["train"].tolist() == [True, True, False, False, False, False]
    assert m["validation"].tolist() == [False, False, True, False, False, False]
    assert m["test"].tolist() == [False, False, False, True, True, False]


def test_operational_audit_mask_excludes_research_and_random_channels():
    df = pd.DataFrame(
        {
            "audit_selected": [True, True, True, False],
            "selection_channel": ["risk_model", "research_sample", "random_audit", "risk_model"],
        }
    )
    mask = operational_audit_mask(df)
    assert mask.tolist() == [True, False, False, False]


def test_clipped_ipw_caps_extreme_weights():
    df = pd.DataFrame({"operational_selection_probability": [0.5, 0.5, 0.5, 1e-9]})
    w = clipped_ipw(df, q=0.5)
    # the extreme weight from the near-zero probability is capped at the median of the rest.
    assert w.max() < 1.0 / 1e-9
    assert np.isclose(w[:3], 2.0).all()


def test_extract_dataset_locates_tables_dir_inside_zip(tmp_path: Path):
    tables = _write_tiny_tables(tmp_path / "src")
    zpath = tmp_path / "shard.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in tables.glob("*.parquet"):
            zf.write(f, f"shard=000/tables/{f.name}")
    out = extract_dataset(zpath, tmp_path / "extracted")
    assert out.name == "tables"
    assert (out / "flat_features.parquet").exists()
