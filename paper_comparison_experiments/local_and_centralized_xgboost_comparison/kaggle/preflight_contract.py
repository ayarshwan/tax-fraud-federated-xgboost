#!/usr/bin/env python3
"""Check the Phase B3 data contract without training a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from b3_config import B3Config, load_b3_config
from contract_utils import feature_names_sha256, key_sha256
from local_central_b3 import _contract_client_stats, _mismatches
from taxsyn_fl.clients import assign_clients
from taxsyn_fl.config import verify_release
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.encoding import encode_frame, fit_category_maps
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
from taxsyn_fl.history import add_causal_history


EXPECTED_CLIENTS = ["CA", "FL", "IL", "NY", "TX"]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def check_contract(config_path: str | Path) -> dict:
    """Prepare data exactly as B3 does and return its contract report."""
    cfg: B3Config = load_b3_config(config_path)
    frame = load_panel(cfg.tables)
    verify_release(cfg.tables, cfg.release, len(frame))
    states_in_panel = sorted(frame["state"].astype(str).unique().tolist())
    frame, feature_names = add_causal_history(frame, FULL54, MONETARY_FOR_DELTAS)
    validate_predictors(feature_names)
    masks = prospective_masks(frame)
    train = frame.loc[masks["train"]].copy()
    validation = frame.loc[masks["validation"]].copy()
    test = frame.loc[masks["test"]].copy()
    for split in (train, validation, test):
        split["client_id"] = assign_clients(split, cfg.topology)

    # Encoding belongs in preflight because B3 must be able to construct every
    # matrix before any of its six plain-XGBoost models is trained.
    category_maps = fit_category_maps(train, feature_names)
    encode_frame(train, feature_names, category_maps)
    encode_frame(validation, feature_names, category_maps)
    encode_frame(test, feature_names, category_maps)

    audited = operational_audit_mask(train).to_numpy()
    audited_idx = np.flatnonzero(audited)
    labels = train["observed_positive_gap"].to_numpy(float)[audited_idx]
    audited_clients = train["client_id"].astype(str).to_numpy()[audited_idx]
    clients = sorted(train["client_id"].astype(str).unique().tolist())
    audited_by_client = _contract_client_stats(audited_clients, labels)
    per_state_positives = {
        state: int(audited_by_client.get(state, {}).get("positives", 0))
        for state in EXPECTED_CLIENTS
    }
    low_positive_states = [
        state for state, positives in per_state_positives.items() if positives < 5
    ]
    zero_positive_states = [
        state for state, positives in per_state_positives.items() if positives == 0
    ]
    checkable = {
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "feature_count": len(feature_names),
        "feature_names_sha256": feature_names_sha256(feature_names),
        "train_keys_sha256": key_sha256(train),
        "test_keys_sha256": key_sha256(test),
        "audited_rows": int(audited.sum()),
        "audited_positives": int(labels.sum()),
        "audited_by_client": audited_by_client,
        "clients": clients,
    }
    mismatches = _mismatches(cfg.contract, checkable)
    if zero_positive_states:
        mismatches.append(
            "audited positives must be nonzero for every state: "
            + ", ".join(zero_positive_states)
        )
    build_info = xgb.build_info()
    return {
        "passed": not mismatches,
        "mismatches": mismatches,
        **checkable,
        "per_state_audited_positives": per_state_positives,
        "low_positive_states": low_positive_states,
        "zero_positive_states": zero_positive_states,
        "xgboost_version": xgb.__version__,
        "use_federated": build_info.get("USE_FEDERATED") is True,
        "states_in_panel": states_in_panel,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = check_contract(args.config)
    _write_json(args.out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    valid = (
        report["passed"]
        and report["clients"] == EXPECTED_CLIENTS
        and report["states_in_panel"] == EXPECTED_CLIENTS
        and not report["zero_positive_states"]
    )
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
