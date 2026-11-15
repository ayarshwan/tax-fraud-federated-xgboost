"""Derive a Phase B2 ``contract:`` block from frozen Phase B1 outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from contract_utils import feature_names_sha256, key_sha256
from taxsyn_fl.data import load_panel
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
from taxsyn_fl.history import add_causal_history


def derive_contract(b1_run: str | Path, tables: str | Path) -> dict:
    run = Path(b1_run).resolve()
    data_contract = json.loads((run / "data_contract.json").read_text(encoding="utf-8"))
    panel = load_panel(tables)
    panel, feature_names = add_causal_history(panel, FULL54, MONETARY_FOR_DELTAS)
    validate_predictors(feature_names)
    del panel
    pseudo = pd.read_parquet(run / "pseudo_targets.parquet", columns=["tax_unit_id", "tax_year"])
    test = pd.read_parquet(run / "test_predictions.parquet", columns=["tax_unit_id", "tax_year"])
    audited_by_client = {
        str(client): {"rows": int(values["rows"]), "positives": int(values["positives"])}
        for client, values in data_contract["operational_audit_by_client"].items()
    }
    return {
        "rows": data_contract["rows"],
        "feature_count": data_contract["feature_count"],
        "feature_names_sha256": feature_names_sha256(feature_names),
        "train_keys_sha256": key_sha256(pseudo),
        "test_keys_sha256": key_sha256(test),
        "audited_rows": data_contract["operational_audits_train"],
        "audited_positives": data_contract["operational_audit_positives_train"],
        "audited_by_client": audited_by_client,
        "clients": data_contract["clients"],
    }


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1-run", required=True)
    parser.add_argument("--tables", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    run = Path(args.b1_run).resolve()
    destination = Path(args.out).resolve()
    if _is_within(destination, run):
        raise ValueError(f"refusing to write inside frozen Phase B1 run directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump({"contract": derive_contract(run, args.tables)}, sort_keys=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
