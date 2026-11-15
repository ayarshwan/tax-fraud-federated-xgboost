"""Phase B2 Direct federated-XGBoost runner with a fail-closed data contract."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from contract_utils import feature_names_sha256, key_sha256
from direct_config import DirectConfig
from taxsyn_fl.clients import assign_clients
from taxsyn_fl.config import verify_release
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.encoding import encode_frame, fit_category_maps
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
from taxsyn_fl.federated_xgb import train_federated_job
from taxsyn_fl.history import add_causal_history
from taxsyn_fl.manifest import environment_record, sha256_file, write_manifest
from taxsyn_fl.metrics import binary_metrics, capture_at_budget, client_report, topk_precision_recall
from taxsyn_fl.pipeline import DEFAULT_PARAMS, _make_arrays, clipped_inverse_propensity


class ContractError(ValueError):
    """The prepared data does not match the expected Phase B2 contract."""


def _client_stats(clients: np.ndarray, labels: np.ndarray) -> dict:
    result = {}
    for client in sorted(set(clients.tolist())):
        selected = clients == client
        positives = int(labels[selected].sum())
        result[str(client)] = {
            "rows": int(selected.sum()),
            "positives": positives,
            "negatives": int(selected.sum()) - positives,
        }
    return result


def _contract_client_stats(clients: np.ndarray, labels: np.ndarray) -> dict:
    return {
        client: {"rows": row["rows"], "positives": row["positives"]}
        for client, row in _client_stats(clients, labels).items()
    }


def _mismatches(expected: dict, actual: dict, prefix: str = "") -> list[str]:
    """Compare only keys supplied by the expected contract, recursively."""
    failures: list[str] = []
    for key, wanted in expected.items():
        field = f"{prefix}.{key}" if prefix else str(key)
        if key not in actual:
            failures.append(f"{field}: missing (expected {wanted!r})")
            continue
        got = actual[key]
        if isinstance(wanted, dict) and isinstance(got, dict):
            failures.extend(_mismatches(wanted, got, field))
        elif got != wanted:
            failures.append(f"{field}: actual {got!r} != expected {wanted!r}")
    return failures


def _number_of_trees(model_path: Path) -> int:
    """Read the tree count from the persisted XGBoost JSON model."""
    model = json.loads(model_path.read_text(encoding="utf-8"))
    gradient_booster = model["learner"]["gradient_booster"]

    def find_trees(value):
        if isinstance(value, dict):
            if isinstance(value.get("trees"), list):
                return value["trees"]
            for child in value.values():
                found = find_trees(child)
                if found is not None:
                    return found
        return None

    trees = find_trees(gradient_booster)
    if trees is None:
        raise ValueError(f"cannot find tree list in XGBoost model JSON: {model_path}")
    return len(trees)


def _guard_output_dir(out: Path) -> None:
    components = (*out.parts, *out.resolve().parts)
    if any(part.lower().startswith("b1_") for part in components):
        raise ValueError(f"refusing Phase B1-looking output path: {out}")
    forbidden = [out / "models" / "student.json", *sorted((out / "models").glob("teacher_fold*.json"))]
    existing = [str(path) for path in forbidden if path.exists()]
    if existing:
        raise ValueError("refusing output directory containing Phase B1 model artifacts: " + ", ".join(existing))


def run_direct_b2(cfg: DirectConfig, out_dir: str | Path) -> dict:
    """Train and evaluate the historical Direct baseline through the repaired FL runtime."""
    started = time.perf_counter()
    out = Path(out_dir)
    _guard_output_dir(out)
    for subdir in ("models", "logs"):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(
        json.dumps(cfg.to_json(), indent=2), encoding="utf-8"
    )

    timings: dict[str, float] = {}
    data_started = time.perf_counter()
    frame = load_panel(cfg.tables)
    data_contract = verify_release(cfg.tables, cfg.release, len(frame))
    frame, feature_names = add_causal_history(frame, FULL54, MONETARY_FOR_DELTAS)
    validate_predictors(feature_names)
    masks = prospective_masks(frame)
    train = frame.loc[masks["train"]].copy()
    validation = frame.loc[masks["validation"]].copy()
    test = frame.loc[masks["test"]].copy()
    for split in (train, validation, test):
        split["client_id"] = assign_clients(split, cfg.topology)
    category_maps = fit_category_maps(train, feature_names)
    x_train, _ = encode_frame(train, feature_names, category_maps)
    x_validation, _ = encode_frame(validation, feature_names, category_maps)
    x_test, _ = encode_frame(test, feature_names, category_maps)

    audited = operational_audit_mask(train).to_numpy()
    audited_idx = np.flatnonzero(audited)
    observed = train["observed_positive_gap"].to_numpy(float)
    propensities = train["operational_selection_probability"].to_numpy(float)
    audited_clients = train["client_id"].to_numpy()[audited_idx]
    audited_labels = observed[audited_idx]
    clients = sorted(train["client_id"].unique().tolist())
    checkable = {
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "feature_count": len(feature_names),
        "feature_names_sha256": feature_names_sha256(feature_names),
        "train_keys_sha256": key_sha256(train),
        "test_keys_sha256": key_sha256(test),
        "audited_rows": int(audited.sum()),
        "audited_positives": int(audited_labels.sum()),
        "audited_by_client": _contract_client_stats(audited_clients, audited_labels),
        "clients": clients,
    }
    failures = _mismatches(cfg.contract, checkable)
    data_contract.update(
        {
            "topology": cfg.topology,
            "feature_count": len(feature_names),
            "split_years": {"train": "2019-2022", "validation": "2023", "test": "2024-2025"},
            "rows": checkable["rows"],
            "latent_positive_prevalence": {
                name: float(split["latent_positive_gap"].mean())
                for name, split in (("train", train), ("validation", validation), ("test", test))
            },
            "operational_audits_train": checkable["audited_rows"],
            "operational_audit_positives_train": checkable["audited_positives"],
            "operational_audit_by_client": _client_stats(audited_clients, audited_labels),
            "clients": clients,
            "feature_names_sha256": checkable["feature_names_sha256"],
            "train_keys_sha256": checkable["train_keys_sha256"],
            "test_keys_sha256": checkable["test_keys_sha256"],
            "contract_check": {"passed": not failures, "mismatches": failures},
        }
    )
    contract_path = out / "data_contract.json"
    contract_path.write_text(json.dumps(data_contract, indent=2, default=str), encoding="utf-8")
    timings["data_s"] = time.perf_counter() - data_started
    if failures:
        raise ContractError("data contract mismatch: " + "; ".join(failures))

    weights = clipped_inverse_propensity(propensities[audited_idx], cfg.ipw_clip_quantile)
    training_rows = pd.DataFrame(
        {
            "tax_unit_id": train.iloc[audited_idx]["tax_unit_id"].to_numpy(),
            "tax_year": train.iloc[audited_idx]["tax_year"].to_numpy(),
            "state": train.iloc[audited_idx]["state"].astype(str).to_numpy(),
            "client_id": audited_clients,
            "observed_label": audited_labels,
            "propensity": propensities[audited_idx],
            "weight": weights,
        }
    )
    training_rows_path = out / "direct_training_rows.parquet"
    training_rows.to_parquet(training_rows_path, index=False)

    params = {
        **DEFAULT_PARAMS,
        **cfg.xgb_params,
        "seed": cfg.seed,
        "scale_pos_weight": cfg.pos_scale,
    }
    model_path = out / "models" / "direct.json"
    train_started = time.perf_counter()
    model, job = train_federated_job(
        _make_arrays(x_train[audited_idx], audited_labels, weights, audited_clients),
        params,
        cfg.rounds,
        model_path,
        tls=cfg.tls,
        timeout=cfg.job_timeout,
        log_dir=out / "logs",
    )
    train_seconds = time.perf_counter() - train_started
    timings["train_s"] = train_seconds

    predict_started = time.perf_counter()
    validation_scores = model.predict(xgb.DMatrix(x_validation))
    test_scores = model.predict(xgb.DMatrix(x_test))
    timings["predict_s"] = time.perf_counter() - predict_started

    latent = test["latent_positive_gap"].to_numpy()
    panel_weight = test["panel_weight"].to_numpy(float)
    gap = test["true_tax_gap_amount"].to_numpy(float)
    metrics = {
        "config_sha256": cfg.sha256(),
        "validation_latent": binary_metrics(
            validation["latent_positive_gap"], validation_scores, validation["panel_weight"]
        ),
        "test_latent": binary_metrics(latent, test_scores, panel_weight),
        "test_topk": {
            "1pct": topk_precision_recall(latent, test_scores, panel_weight, 0.01),
            "5pct": topk_precision_recall(latent, test_scores, panel_weight, 0.05),
        },
        "capture": {
            "1pct": capture_at_budget(gap, test_scores, panel_weight, 0.01),
            "5pct": capture_at_budget(gap, test_scores, panel_weight, 0.05),
        },
        "test_clients": client_report(
            latent, test_scores, test["client_id"].to_numpy(), panel_weight, gap
        ),
    }
    predictions_path = out / "test_predictions.parquet"
    pd.DataFrame(
        {
            "tax_unit_id": test["tax_unit_id"].to_numpy(),
            "tax_year": test["tax_year"].to_numpy(),
            "state": test["state"].astype(str).to_numpy(),
            "client_id": test["client_id"].to_numpy(),
            "latent_positive_gap": latent,
            "true_tax_gap_amount": gap,
            "panel_weight": panel_weight,
            "score": test_scores,
        }
    ).to_parquet(predictions_path, index=False)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    model_sha256 = sha256_file(model_path)
    model_bytes = model_path.stat().st_size
    number_of_trees = _number_of_trees(model_path)
    weight_stats = {
        "min": float(weights.min()),
        "max": float(weights.max()),
        "mean": float(weights.mean()),
        "sum": float(weights.sum()),
    }
    training_record = {
        "clients": _client_stats(audited_clients, audited_labels),
        "weight": weight_stats,
        "weight_stats": weight_stats,
        "params": params,
        "rounds": cfg.rounds,
        "seed": cfg.seed,
        "ipw_clip_quantile": cfg.ipw_clip_quantile,
        "job": job.to_json(),
        "artifact": "models/direct.json",
        "model_sha256": model_sha256,
        "model_bytes": model_bytes,
        "number_of_trees": number_of_trees,
        "sha256": model_sha256,
        "bytes": model_bytes,
        "trees": number_of_trees,
        "seconds": round(train_seconds, 2),
    }
    training_path = out / "direct_training.json"
    training_path.write_text(json.dumps(training_record, indent=2), encoding="utf-8")

    timings["total_s"] = time.perf_counter() - started
    write_manifest(
        out,
        {
            "method": "Direct federated XGBoost (G_XGB_DIRECT)",
            "global_model": "models/direct.json",
            "config": cfg.to_json(),
            "config_sha256": cfg.sha256(),
            "environment": environment_record(),
            "data_contract": data_contract,
            "job": job.to_json(),
            "timings_seconds": {name: round(value, 2) for name, value in timings.items()},
        },
        [
            model_path,
            predictions_path,
            training_rows_path,
            metrics_path,
            training_path,
            contract_path,
            out / "run_config.json",
        ],
    )
    return metrics
