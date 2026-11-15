"""Phase B3 local and centralized plain-XGBoost reference models.

Each local model sees only its own state's operational audits and clips inverse-propensity
weights at that state's 97.5% quantile.  The centralized reference sees all operational
audits and clips against the pooled audited-weight distribution, exactly matching Direct's
label and weight semantics.  There is no oversampling, SMOTE, tuning, or federated
communication.  A local model with 1--4 positives is trained and flagged; zero audited rows
or zero positives is a hard error.  Local models are evaluated on their own state (with
state-relative 1%/5% row budgets), and only aggregates of those metrics are reported because
scores produced by different local models are not comparable as one pooled score.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from b3_config import B3Config
from contract_utils import feature_names_sha256, key_sha256
from taxsyn_fl.clients import assign_clients
from taxsyn_fl.config import verify_release
from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
from taxsyn_fl.encoding import encode_frame, fit_category_maps
from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
from taxsyn_fl.history import add_causal_history
from taxsyn_fl.manifest import environment_record, sha256_file, write_manifest
from taxsyn_fl.metrics import binary_metrics, capture_at_budget, client_report, topk_precision_recall
from taxsyn_fl.pipeline import DEFAULT_PARAMS, clipped_inverse_propensity


EXPECTED_STATES = ["CA", "FL", "IL", "NY", "TX"]


class ContractError(ValueError):
    """The prepared data does not match the expected Phase B3 contract."""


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
    forbidden_prefix = next(
        (part for part in components if part.lower().startswith(("b1_", "b2_"))), None
    )
    if forbidden_prefix is not None:
        raise ValueError(f"refusing Phase B1/B2-looking output path: {out}")
    models = out / "models"
    forbidden = [models / "student.json", models / "direct.json", *sorted(models.glob("teacher_fold*.json"))]
    existing = [str(path) for path in forbidden if path.exists()]
    if existing:
        raise ValueError(
            "refusing output directory containing Phase B1/B2 model artifacts: " + ", ".join(existing)
        )


def _aggregate(values) -> dict:
    vals = np.asarray(list(values), dtype=float)
    return {
        "mean": float(vals.mean()),
        "worst": float(vals.min()),
        "std": float(vals.std(ddof=0)),
        "range": float(vals.max() - vals.min()),
    }


def _weight_stats(weights: np.ndarray, propensities: np.ndarray, quantile: float) -> dict:
    raw = 1.0 / np.clip(np.asarray(propensities, float), 1e-6, 1.0)
    return {
        "min": float(weights.min()),
        "max": float(weights.max()),
        "mean": float(weights.mean()),
        "sum": float(weights.sum()),
        "clip_cap": float(np.quantile(raw, quantile)),
    }


def _training_record(
    *, scope: str, rows: int, positives: int, feature_count: int, params: dict,
    rounds: int, seed: int, weights: np.ndarray, propensities: np.ndarray,
    quantile: float, model_path: Path, out: Path, train_seconds: float,
) -> dict:
    return {
        "scope": scope,
        "training_rows": int(rows),
        "positives": int(positives),
        "negatives": int(rows - positives),
        "feature_count": int(feature_count),
        "objective": params["objective"],
        "params": params,
        "rounds": int(rounds),
        "seed": int(seed),
        "weight_stats": _weight_stats(weights, propensities, quantile),
        "number_of_trees": _number_of_trees(model_path),
        "model_path": str(model_path.relative_to(out)).replace("\\", "/"),
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size,
        "train_seconds": float(train_seconds),
        "low_positive_warning": bool(positives < 5),
    }


def run_b3(cfg: B3Config, out_dir: str | Path) -> dict:
    """Train five isolated state models and one pooled, non-federated reference model."""
    started = time.perf_counter()
    out = Path(out_dir)
    _guard_output_dir(out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    run_config_path = out / "run_config.json"
    run_config_path.write_text(json.dumps(cfg.to_json(), indent=2), encoding="utf-8")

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

    audited_mask = operational_audit_mask(train).to_numpy()
    audited_idx = np.flatnonzero(audited_mask)
    observed = train["observed_positive_gap"].to_numpy(float)
    propensities = train["operational_selection_probability"].to_numpy(float)
    train_clients = train["client_id"].astype(str).to_numpy()
    audited_clients = train_clients[audited_idx]
    audited_labels = observed[audited_idx]
    states = sorted(train["client_id"].astype(str).unique().tolist())
    checkable = {
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "feature_count": len(feature_names),
        "feature_names_sha256": feature_names_sha256(feature_names),
        "train_keys_sha256": key_sha256(train),
        "test_keys_sha256": key_sha256(test),
        "audited_rows": int(audited_mask.sum()),
        "audited_positives": int(audited_labels.sum()),
        "audited_by_client": _contract_client_stats(audited_clients, audited_labels),
        "clients": states,
    }
    failures = _mismatches(cfg.contract, checkable)
    if states != EXPECTED_STATES:
        failures.append(f"clients: actual {states!r} != required {EXPECTED_STATES!r}")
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
            "clients": states,
            "feature_names_sha256": checkable["feature_names_sha256"],
            "train_keys_sha256": checkable["train_keys_sha256"],
            "test_keys_sha256": checkable["test_keys_sha256"],
            "contract_check": {"passed": not failures, "mismatches": failures},
        }
    )
    contract_path = out / "data_contract.json"
    contract_path.write_text(json.dumps(data_contract, indent=2, default=str), encoding="utf-8")
    timings = {"data_s": time.perf_counter() - data_started}
    if failures:
        raise ContractError("data contract mismatch: " + "; ".join(failures))

    params = {
        **DEFAULT_PARAMS,
        **cfg.xgb_params,
        "seed": cfg.seed,
        "scale_pos_weight": cfg.pos_scale,
    }
    central_weights = clipped_inverse_propensity(
        propensities[audited_idx], cfg.ipw_clip_quantile
    )
    local_weights = np.empty(len(audited_idx), dtype=float)
    local_models: dict[str, xgb.Booster] = {}
    model_records: dict[str, dict] = {}
    local_train_total = 0.0

    state_context = {}
    state_indices = {}
    for state in states:
        state_train = train_clients == state
        state_audited_pos = np.flatnonzero(audited_clients == state)
        state_idx = audited_idx[state_audited_pos]
        positives = int(observed[state_idx].sum())
        if len(state_idx) == 0:
            raise ValueError(f"state {state} has 0 audited training rows")
        if positives == 0:
            raise ValueError(f"state {state} has 0 audited positives")
        state_indices[state] = (state_audited_pos, state_idx, positives)
        state_context[state] = {
            "train_rows_all": int(state_train.sum()),
            "audited_rows": int(len(state_idx)),
            "audited_positives": positives,
            "test_rows": int((test["client_id"].astype(str).to_numpy() == state).sum()),
        }

    for state in states:
        state_audited_pos, state_idx, positives = state_indices[state]
        weights = clipped_inverse_propensity(propensities[state_idx], cfg.ipw_clip_quantile)
        local_weights[state_audited_pos] = weights
        model_path = out / "models" / f"local_{state}.json"
        train_started = time.perf_counter()
        model = xgb.train(
            params,
            xgb.DMatrix(x_train[state_idx], label=observed[state_idx], weight=weights),
            num_boost_round=cfg.rounds,
        )
        elapsed = time.perf_counter() - train_started
        local_train_total += elapsed
        model.save_model(str(model_path))
        local_models[state] = model
        model_records[state] = _training_record(
            scope=state, rows=len(state_idx), positives=positives,
            feature_count=len(feature_names), params=params, rounds=cfg.rounds, seed=cfg.seed,
            weights=weights, propensities=propensities[state_idx],
            quantile=cfg.ipw_clip_quantile, model_path=model_path, out=out,
            train_seconds=elapsed,
        )
    timings["local_train_total_s"] = local_train_total

    central_path = out / "models" / "centralized.json"
    central_started = time.perf_counter()
    central_model = xgb.train(
        params,
        xgb.DMatrix(
            x_train[audited_idx], label=audited_labels, weight=central_weights
        ),
        num_boost_round=cfg.rounds,
    )
    central_elapsed = time.perf_counter() - central_started
    timings["central_train_s"] = central_elapsed
    central_model.save_model(str(central_path))
    model_records["centralized"] = _training_record(
        scope="all_states", rows=len(audited_idx), positives=int(audited_labels.sum()),
        feature_count=len(feature_names), params=params, rounds=cfg.rounds, seed=cfg.seed,
        weights=central_weights, propensities=propensities[audited_idx],
        quantile=cfg.ipw_clip_quantile, model_path=central_path, out=out,
        train_seconds=central_elapsed,
    )

    training_rows_path = out / "training_rows.parquet"
    pd.DataFrame(
        {
            "tax_unit_id": train.iloc[audited_idx]["tax_unit_id"].to_numpy(),
            "tax_year": train.iloc[audited_idx]["tax_year"].to_numpy(),
            "state": train.iloc[audited_idx]["state"].astype(str).to_numpy(),
            "client_id": audited_clients,
            "observed_label": audited_labels,
            "propensity": propensities[audited_idx],
            "weight_local": local_weights,
            "weight_central": central_weights,
        }
    ).to_parquet(training_rows_path, index=False)

    training_summary_path = out / "training_summary.json"
    training_summary = {"models": model_records, "state_context": state_context}
    training_summary_path.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")

    predict_started = time.perf_counter()
    dtest = xgb.DMatrix(x_test)
    local_scores = {state: model.predict(dtest) for state, model in local_models.items()}
    central_test_scores = central_model.predict(dtest)
    central_validation_scores = central_model.predict(xgb.DMatrix(x_validation))
    timings["predict_s"] = time.perf_counter() - predict_started

    latent = test["latent_positive_gap"].to_numpy()
    panel_weight = test["panel_weight"].to_numpy(float)
    gap = test["true_tax_gap_amount"].to_numpy(float)
    test_clients = test["client_id"].astype(str).to_numpy()
    own_state = {}
    cross_auprc = {}
    cross_auroc = {}
    for train_state in states:
        cross_auprc[train_state] = {}
        cross_auroc[train_state] = {}
        for test_state in states:
            selected = test_clients == test_state
            scored = binary_metrics(
                latent[selected], local_scores[train_state][selected], panel_weight[selected]
            )
            cross_auprc[train_state][test_state] = scored["auprc"]
            cross_auroc[train_state][test_state] = scored["auroc"]
        selected = test_clients == train_state
        scores = local_scores[train_state][selected]
        row = {
            "rows": int(selected.sum()),
            "positives": int(latent[selected].sum()),
            **binary_metrics(latent[selected], scores, panel_weight[selected]),
            "top1pct": topk_precision_recall(
                latent[selected], scores, panel_weight[selected], 0.01
            ),
            "top5pct": topk_precision_recall(
                latent[selected], scores, panel_weight[selected], 0.05
            ),
            "capture_1pct": capture_at_budget(
                gap[selected], scores, panel_weight[selected], 0.01
            ),
            "capture_5pct": capture_at_budget(
                gap[selected], scores, panel_weight[selected], 0.05
            ),
        }
        own_state[train_state] = row

    metrics = {
        "config_sha256": cfg.sha256(),
        "local": {
            "own_state": own_state,
            "aggregate_auprc": _aggregate(row["auprc"] for row in own_state.values()),
            "aggregate_capture_5pct": _aggregate(
                row["capture_5pct"] for row in own_state.values()
            ),
            "cross_state_auprc": cross_auprc,
            "cross_state_auroc": cross_auroc,
        },
        "centralized": {
            "validation_latent": binary_metrics(
                validation["latent_positive_gap"], central_validation_scores,
                validation["panel_weight"],
            ),
            "test_latent": binary_metrics(latent, central_test_scores, panel_weight),
            "test_topk": {
                "1pct": topk_precision_recall(latent, central_test_scores, panel_weight, 0.01),
                "5pct": topk_precision_recall(latent, central_test_scores, panel_weight, 0.05),
            },
            "capture": {
                "1pct": capture_at_budget(gap, central_test_scores, panel_weight, 0.01),
                "5pct": capture_at_budget(gap, central_test_scores, panel_weight, 0.05),
            },
            "test_clients": client_report(
                latent, central_test_scores, test_clients, panel_weight, gap
            ),
        },
    }

    local_predictions_path = out / "local_scores_test.parquet"
    local_predictions = pd.DataFrame(
        {
            "tax_unit_id": test["tax_unit_id"].to_numpy(),
            "tax_year": test["tax_year"].to_numpy(),
            "state": test["state"].astype(str).to_numpy(),
            "client_id": test_clients,
            "latent_positive_gap": latent,
            "true_tax_gap_amount": gap,
            "panel_weight": panel_weight,
        }
    )
    for state in states:
        local_predictions[f"score_{state}"] = local_scores[state]
    local_predictions.to_parquet(local_predictions_path, index=False)

    central_predictions_path = out / "centralized_test_predictions.parquet"
    pd.DataFrame(
        {
            "tax_unit_id": test["tax_unit_id"].to_numpy(),
            "tax_year": test["tax_year"].to_numpy(),
            "state": test["state"].astype(str).to_numpy(),
            "client_id": test_clients,
            "latent_positive_gap": latent,
            "true_tax_gap_amount": gap,
            "panel_weight": panel_weight,
            "score": central_test_scores,
        }
    ).to_parquet(central_predictions_path, index=False)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    timings["total_s"] = time.perf_counter() - started
    model_paths = [out / "models" / f"local_{state}.json" for state in states] + [central_path]
    artifacts = model_paths + [
        local_predictions_path,
        central_predictions_path,
        training_rows_path,
        training_summary_path,
        metrics_path,
        contract_path,
        run_config_path,
    ]
    write_manifest(
        out,
        {
            "method": "Local (x5) and Centralized XGBoost references (L_XGB_*, C_XGB)",
            "config": cfg.to_json(),
            "config_sha256": cfg.sha256(),
            "environment": environment_record(),
            "data_contract": data_contract,
            "timings_seconds": {name: round(value, 2) for name, value in timings.items()},
        },
        artifacts,
    )
    return metrics
