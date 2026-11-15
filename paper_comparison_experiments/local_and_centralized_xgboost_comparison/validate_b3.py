#!/usr/bin/env python3
"""Independently validate a completed Phase B3 local/centralized XGBoost run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from taxsyn_fl.clients import assign_clients
    from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
    from taxsyn_fl.encoding import encode_frame, fit_category_maps
    from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
    from taxsyn_fl.history import add_causal_history
    from taxsyn_fl.metrics import (
        binary_metrics,
        capture_at_budget,
        client_report,
        topk_precision_recall,
    )
except ModuleNotFoundError:  # Allow execution from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from taxsyn_fl.clients import assign_clients
    from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
    from taxsyn_fl.encoding import encode_frame, fit_category_maps
    from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
    from taxsyn_fl.history import add_causal_history
    from taxsyn_fl.metrics import (
        binary_metrics,
        capture_at_budget,
        client_report,
        topk_precision_recall,
    )


Check = Callable[[], str]
CLIENTS = ["CA", "FL", "IL", "NY", "TX"]
LOCAL_PREDICTION_COLUMNS = [
    "tax_unit_id", "tax_year", "state", "client_id", "latent_positive_gap",
    "true_tax_gap_amount", "panel_weight", *[f"score_{state}" for state in CLIENTS],
]
CENTRAL_PREDICTION_COLUMNS = [
    "tax_unit_id", "tax_year", "state", "client_id", "latent_positive_gap",
    "true_tax_gap_amount", "panel_weight", "score",
]
DEFAULT_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "max_depth": 6,
    "eta": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 2.0,
    "lambda": 1.0,
    "nthread": 2,
    "seed": 20260819,
}


def feature_names_sha256(feature_names: Iterable[str]) -> str:
    """Locally implement the ordered feature-name contract hash."""
    payload = "\n".join(str(name) for name in feature_names)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def key_sha256(frame: pd.DataFrame) -> str:
    """Locally implement the ordered ``tax_unit_id|tax_year`` contract hash."""
    missing = {"tax_unit_id", "tax_year"} - set(frame.columns)
    if missing:
        raise ValueError(f"key frame is missing columns: {sorted(missing)}")
    lines = frame["tax_unit_id"].astype(str) + "|" + frame["tax_year"].astype(str) + "\n"
    return hashlib.sha256("".join(lines.tolist()).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path.name} is not a JSON object")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_count(model: dict) -> int:
    def find(value):
        if isinstance(value, dict):
            if isinstance(value.get("trees"), list):
                return len(value["trees"])
            for child in value.values():
                found = find(child)
                if found is not None:
                    return found
        return None

    count = find(model["learner"]["gradient_booster"])
    if count is None:
        raise AssertionError("cannot find tree list in XGBoost model JSON")
    return int(count)


def _clipped_ipw(propensity, quantile: float) -> np.ndarray:
    raw = 1.0 / np.clip(np.asarray(propensity, float), 1e-6, 1.0)
    return np.minimum(raw, np.quantile(raw, quantile))


def _aggregate(values) -> dict:
    array = np.asarray(list(values), dtype=float)
    return {
        "mean": float(array.mean()),
        "worst": float(array.min()),
        "std": float(array.std(ddof=0)),
        "range": float(array.max() - array.min()),
    }


def _assert_close(actual, expected, path: str, atol: float = 1e-9) -> None:
    """Recursively compare metric structures, requiring all expected fields."""
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping), f"{path} is not an object"
        for key, value in expected.items():
            assert key in actual, f"{path}.{key} missing"
            _assert_close(actual[key], value, f"{path}.{key}", atol)
    elif isinstance(expected, (float, np.floating)):
        assert np.isclose(float(actual), float(expected), atol=atol, rtol=0), (
            f"{path} mismatch: {actual!r} != {expected!r}"
        )
    else:
        assert actual == expected, f"{path} mismatch: {actual!r} != {expected!r}"


def _has_key(value, forbidden: set[str]) -> bool:
    if isinstance(value, dict):
        return bool(forbidden & set(value)) or any(_has_key(v, forbidden) for v in value.values())
    if isinstance(value, list):
        return any(_has_key(v, forbidden) for v in value)
    return False


def validate_run(run_dir: str | Path, tables_dir: str | Path, retrain: bool = False) -> dict:
    """Collect all independent validation results for a Phase B3 run."""
    run = Path(run_dir)
    tables = Path(tables_dir)
    checks: list[dict] = []
    prepared: dict = {}

    def record(name: str, check: Check) -> None:
        try:
            detail = check()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001 - an audit must collect every failure
            checks.append({
                "name": name,
                "passed": False,
                "detail": f"{type(exc).__name__}: {exc}",
            })

    def raw_data() -> dict:
        if not prepared:
            frame = load_panel(tables)
            frame, features = add_causal_history(frame, FULL54, MONETARY_FOR_DELTAS)
            masks = prospective_masks(frame)
            splits = {name: frame.loc[mask].copy() for name, mask in masks.items()}
            for split in splits.values():
                split["client_id"] = assign_clients(split, "state5")
            maps = fit_category_maps(splits["train"], features)
            x_train, _ = encode_frame(splits["train"], features, maps)
            x_test, _ = encode_frame(splits["test"], features, maps)
            prepared.update(
                frame=frame, features=features, x_train=x_train, x_test=x_test, **splits
            )
        return prepared

    def artifacts_present() -> str:
        required = [
            *[f"models/local_{state}.json" for state in CLIENTS],
            "models/centralized.json", "local_scores_test.parquet",
            "centralized_test_predictions.parquet", "training_rows.parquet",
            "training_summary.json", "metrics.json", "data_contract.json",
            "run_config.json", "run_manifest.json",
        ]
        missing = [relative for relative in required if not (run / relative).is_file()]
        assert not missing, f"missing: {missing}"
        return f"all {len(required)} required artifacts present"

    def manifest_checksums() -> str:
        artifacts = _read_json(run / "run_manifest.json")["artifacts"]
        assert isinstance(artifacts, dict) and artifacts, "manifest artifacts is empty"
        bad = []
        root = run.resolve()
        for relative, expected in artifacts.items():
            path = (run / relative).resolve()
            assert path.is_relative_to(root), f"artifact escapes run directory: {relative}"
            if not path.is_file():
                bad.append(f"{relative} missing")
                continue
            if _sha256_file(path) != expected.get("sha256"):
                bad.append(f"{relative} sha256")
            if path.stat().st_size != expected.get("bytes"):
                bad.append(f"{relative} bytes")
        assert not bad, f"mismatches: {bad}"
        return f"verified sha256 and bytes for {len(artifacts)} manifested artifacts"

    def phase_isolation() -> str:
        forbidden = [
            run / "models" / "student.json", run / "models" / "direct.json",
            run / "pseudo_targets.parquet", run / "teacher_scores.parquet",
            run / "direct_training_rows.parquet",
            *sorted((run / "models").glob("teacher_fold*.json")),
        ]
        found = [str(path.relative_to(run)) for path in forbidden if path.exists()]
        assert not found, f"foreign Phase B1/B2 artifacts found: {found}"
        manifest = _read_json(run / "run_manifest.json")
        assert not _has_key(manifest, {"job", "student_job"}), (
            "manifest contains a federated job/student_job record"
        )
        return "no B1/B2 artifacts or federated job records"

    def contract_and_split_counts() -> str:
        config = _read_json(run / "run_config.json")
        contract = config.get("contract") or {}
        recorded = _read_json(run / "data_contract.json")
        assert recorded["contract_check"]["passed"] is True, "recorded contract check did not pass"
        data = raw_data()
        actual_rows = {name: len(data[name]) for name in ("train", "validation", "test")}
        expected_rows = contract.get(
            "rows", {"train": 400000, "validation": 100000, "test": 200000}
        )
        assert actual_rows == expected_rows, f"split rows {actual_rows} != {expected_rows}"
        assert recorded.get("rows") == actual_rows, "data_contract split rows mismatch"
        features = data["features"]
        feature_count = len(features)
        feature_hash = feature_names_sha256(features)
        train_hash = key_sha256(data["train"])
        test_hash = key_sha256(data["test"])
        for source_name, source in (("run_config contract", contract), ("data_contract", recorded)):
            for name, actual in (
                ("feature_count", feature_count),
                ("feature_names_sha256", feature_hash),
                ("train_keys_sha256", train_hash),
                ("test_keys_sha256", test_hash),
            ):
                assert name in source, f"{source_name} missing {name}"
                assert source[name] == actual, f"{source_name} {name} mismatch"
        clients = sorted(data["train"]["client_id"].astype(str).unique().tolist())
        assert clients == CLIENTS, f"clients are {clients}, expected {CLIENTS}"
        assert contract.get("clients", CLIENTS) == CLIENTS, "contract clients are not state5"
        assert recorded.get("clients") == CLIENTS, "data_contract clients are not state5"
        return f"rows {actual_rows}; {feature_count} features; clients {clients}"

    def training_rows_are_operational_audits() -> str:
        train = raw_data()["train"]
        expected = train.loc[operational_audit_mask(train)].copy()
        actual = pd.read_parquet(run / "training_rows.parquet")
        keys = ["tax_unit_id", "tax_year"]
        assert not actual.duplicated(keys).any(), "duplicate training keys"
        assert len(actual) == len(expected), f"training rows {len(actual)} != audits {len(expected)}"
        actual_keys = set(actual[keys].itertuples(index=False, name=None))
        expected_keys = set(expected[keys].itertuples(index=False, name=None))
        assert actual_keys == expected_keys, "training keys do not equal operational-audit keys"
        aligned = train.set_index(keys).reindex(pd.MultiIndex.from_frame(actual[keys]))
        assert operational_audit_mask(aligned).to_numpy(bool).all(), "unaudited row included"
        channel = aligned["selection_channel"].fillna("").astype(str).str.lower()
        assert not channel.str.contains("research|random").any(), "research/random row included"
        config_contract = _read_json(run / "run_config.json").get("contract") or {}
        if "audited_rows" in config_contract:
            assert len(actual) == int(config_contract["audited_rows"]), "audited_rows mismatch"
        data_contract = _read_json(run / "data_contract.json")
        assert len(actual) == int(data_contract["operational_audits_train"]), (
            "data_contract audited count mismatch"
        )
        return f"exactly {len(actual)} unique operational audits"

    def labels_and_weights() -> str:
        train = raw_data()["train"]
        audited = train.loc[operational_audit_mask(train)].copy()
        actual = pd.read_parquet(run / "training_rows.parquet")
        keys = ["tax_unit_id", "tax_year"]
        assert not actual.duplicated(keys).any(), "duplicate training keys"
        aligned = audited.set_index(keys).reindex(pd.MultiIndex.from_frame(actual[keys]))
        assert not aligned.isna().all(axis=1).any(), "non-audit key in training rows"
        labels = aligned["observed_positive_gap"].to_numpy(float)
        propensity = aligned["operational_selection_probability"].to_numpy(float)
        assert np.array_equal(actual["observed_label"].to_numpy(float), labels), (
            "observed labels differ from raw labels"
        )
        assert actual["state"].astype(str).reset_index(drop=True).equals(
            aligned["state"].astype(str).reset_index(drop=True)
        ), "states differ from raw data"
        assert actual["client_id"].astype(str).reset_index(drop=True).equals(
            aligned["client_id"].astype(str).reset_index(drop=True)
        ), "client ids differ from raw data"
        actual_propensity = actual["propensity"].to_numpy(float)
        assert np.array_equal(actual_propensity, propensity), "propensities differ from raw data"
        assert np.isfinite(actual_propensity).all(), "non-finite propensity"
        assert ((actual_propensity > 0) & (actual_propensity <= 1)).all(), (
            "propensity outside (0, 1]"
        )
        quantile = float(_read_json(run / "run_config.json")["ipw_clip_quantile"])
        central = _clipped_ipw(propensity, quantile)
        assert np.allclose(actual["weight_central"].to_numpy(float), central, atol=1e-9, rtol=0), (
            "central IPW mismatch"
        )
        clients = aligned["client_id"].astype(str).to_numpy()
        local = np.empty(len(actual), dtype=float)
        for state in CLIENTS:
            selected = clients == state
            local[selected] = _clipped_ipw(propensity[selected], quantile)
        assert np.allclose(actual["weight_local"].to_numpy(float), local, atol=1e-9, rtol=0), (
            "local IPW mismatch"
        )
        return f"{len(actual)} labels, propensities, local IPWs, and pooled IPWs reproduced"

    def local_isolation_and_counts() -> str:
        rows = pd.read_parquet(run / "training_rows.parquet")
        summary = _read_json(run / "training_summary.json")["models"]
        config_contract = _read_json(run / "run_config.json").get("contract") or {}
        expected_config = config_contract.get("audited_by_client")
        expected_recorded = _read_json(run / "data_contract.json")["operational_audit_by_client"]
        for state in CLIENTS:
            selected = rows["client_id"].astype(str) == state
            count = int(selected.sum())
            positives = int(rows.loc[selected, "observed_label"].sum())
            record = summary[state]
            assert record["scope"] == state, f"{state} scope mismatch"
            assert int(record["training_rows"]) == count, f"{state} training_rows mismatch"
            assert int(record["positives"]) == positives, f"{state} positives mismatch"
            assert bool(record["low_positive_warning"]) == (positives < 5), (
                f"{state} low_positive_warning mismatch"
            )
            assert positives >= 1, f"{state} has no positive training row"
            for source_name, source in (("run_config", expected_config), ("data_contract", expected_recorded)):
                if source is not None:
                    assert int(source[state]["rows"]) == count, f"{source_name} {state} rows mismatch"
                    assert int(source[state]["positives"]) == positives, (
                        f"{source_name} {state} positives mismatch"
                    )
        central = summary["centralized"]
        assert central["scope"] == "all_states", "centralized scope mismatch"
        assert int(central["training_rows"]) == len(rows), "centralized training_rows mismatch"
        central_positives = int(rows["observed_label"].sum())
        assert int(central["positives"]) == central_positives, "centralized positives mismatch"
        assert bool(central["low_positive_warning"]) == (central_positives < 5), (
            "centralized low_positive_warning mismatch"
        )
        return f"five isolated state counts and pooled count validated ({len(rows)} total)"

    def no_leakage() -> str:
        features = raw_data()["features"]
        validate_predictors(features)
        training_columns = list(pd.read_parquet(run / "training_rows.parquet").columns)
        bad = [column for column in training_columns if "latent" in column.lower() or "true_tax_gap" in column.lower()]
        assert not bad, f"forbidden training columns: {bad}"
        local_columns = list(pd.read_parquet(run / "local_scores_test.parquet").columns)
        central_columns = list(pd.read_parquet(run / "centralized_test_predictions.parquet").columns)
        assert local_columns == LOCAL_PREDICTION_COLUMNS, f"local prediction columns are {local_columns}"
        assert central_columns == CENTRAL_PREDICTION_COLUMNS, (
            f"central prediction columns are {central_columns}"
        )
        return f"{len(features)} predictors validated; evaluator columns confined to predictions"

    def model_artifacts() -> str:
        config = _read_json(run / "run_config.json")
        summary = _read_json(run / "training_summary.json")["models"]
        manifest = _read_json(run / "run_manifest.json")["artifacts"]
        expected_params = {
            **DEFAULT_PARAMS,
            **(config.get("xgb_params") or {}),
            "seed": int(config["seed"]),
            "scale_pos_weight": float(config["pos_scale"]),
        }
        for name, relative in [
            *[(state, f"models/local_{state}.json") for state in CLIENTS],
            ("centralized", "models/centralized.json"),
        ]:
            path = run / relative
            model = _read_json(path)
            learner = model["learner"]
            assert learner["objective"]["name"] == "binary:logistic", f"{name} wrong objective"
            scale = float(learner["objective"]["reg_loss_param"]["scale_pos_weight"])
            assert np.isclose(scale, float(config["pos_scale"]), atol=0, rtol=0), (
                f"{name} scale_pos_weight mismatch"
            )
            trees = _tree_count(model)
            assert trees == int(config["rounds"]), f"{name} trees {trees} != rounds"
            digest = _sha256_file(path)
            record = summary[name]
            assert digest == record["model_sha256"], f"{name} training_summary sha256 mismatch"
            assert path.stat().st_size == int(record["model_bytes"]), f"{name} model bytes mismatch"
            assert digest == manifest[relative]["sha256"], f"{name} manifest sha256 mismatch"
            assert record["params"] == expected_params, f"{name} params mismatch"
            assert int(record["rounds"]) == int(config["rounds"]), f"{name} rounds mismatch"
            assert int(record["seed"]) == int(config["seed"]), f"{name} seed mismatch"
        return f"six binary-logistic models, params, trees, sizes, and hashes validated"

    def models_reproduce_scores() -> str:
        data = raw_data()
        local = pd.read_parquet(run / "local_scores_test.parquet")
        central = pd.read_parquet(run / "centralized_test_predictions.parquet")
        keys = ["tax_unit_id", "tax_year"]
        expected_keys = data["test"][keys].reset_index(drop=True)
        assert expected_keys.equals(local[keys].reset_index(drop=True)), (
            "local reconstructed test keys differ in value or order"
        )
        assert expected_keys.equals(central[keys].reset_index(drop=True)), (
            "central reconstructed test keys differ in value or order"
        )
        dtest = xgb.DMatrix(data["x_test"])
        maximum = 0.0
        for state in CLIENTS:
            actual = xgb.Booster(model_file=str(run / "models" / f"local_{state}.json")).predict(dtest)
            expected = local[f"score_{state}"].to_numpy()
            diff = float(np.max(np.abs(actual - expected)))
            maximum = max(maximum, diff)
            assert np.allclose(actual, expected, atol=1e-5, rtol=0), (
                f"local_{state}/score mismatch; max abs diff {diff:.9g}"
            )
        actual = xgb.Booster(model_file=str(run / "models" / "centralized.json")).predict(dtest)
        expected = central["score"].to_numpy()
        diff = float(np.max(np.abs(actual - expected)))
        maximum = max(maximum, diff)
        assert np.allclose(actual, expected, atol=1e-5, rtol=0), (
            f"centralized/score mismatch; max abs diff {diff:.9g}"
        )
        return f"six score vectors reproduced; max abs diff {maximum:.9g}"

    def metrics_recomputed() -> str:
        local = pd.read_parquet(run / "local_scores_test.parquet")
        central = pd.read_parquet(run / "centralized_test_predictions.parquet")
        stored = _read_json(run / "metrics.json")
        clients = local["client_id"].astype(str).to_numpy()
        labels = local["latent_positive_gap"].to_numpy()
        weights = local["panel_weight"].to_numpy()
        gaps = local["true_tax_gap_amount"].to_numpy()
        own = {}
        cross_auprc = {state: {} for state in CLIENTS}
        cross_auroc = {state: {} for state in CLIENTS}
        for train_state in CLIENTS:
            scores_all = local[f"score_{train_state}"].to_numpy()
            for test_state in CLIENTS:
                selected = clients == test_state
                scored = binary_metrics(labels[selected], scores_all[selected], weights[selected])
                cross_auprc[train_state][test_state] = scored["auprc"]
                cross_auroc[train_state][test_state] = scored["auroc"]
            selected = clients == train_state
            scores = scores_all[selected]
            own[train_state] = {
                "rows": int(selected.sum()),
                "positives": int(labels[selected].sum()),
                **binary_metrics(labels[selected], scores, weights[selected]),
                "top1pct": topk_precision_recall(labels[selected], scores, weights[selected], 0.01),
                "top5pct": topk_precision_recall(labels[selected], scores, weights[selected], 0.05),
                "capture_1pct": capture_at_budget(gaps[selected], scores, weights[selected], 0.01),
                "capture_5pct": capture_at_budget(gaps[selected], scores, weights[selected], 0.05),
            }
        expected_local = {
            "own_state": own,
            "aggregate_auprc": _aggregate(row["auprc"] for row in own.values()),
            "aggregate_capture_5pct": _aggregate(row["capture_5pct"] for row in own.values()),
            "cross_state_auprc": cross_auprc,
            "cross_state_auroc": cross_auroc,
        }
        _assert_close(stored["local"], expected_local, "local")
        for state in CLIENTS:
            assert np.isclose(
                float(stored["local"]["cross_state_auprc"][state][state]),
                float(stored["local"]["own_state"][state]["auprc"]), atol=1e-9, rtol=0,
            ), f"{state} cross-state diagonal != own-state AUPRC"
        central_labels = central["latent_positive_gap"].to_numpy()
        central_scores = central["score"].to_numpy()
        central_weights = central["panel_weight"].to_numpy()
        central_gaps = central["true_tax_gap_amount"].to_numpy()
        central_clients = central["client_id"].astype(str).to_numpy()
        expected_central = {
            "test_latent": binary_metrics(central_labels, central_scores, central_weights),
            "test_topk": {
                "1pct": topk_precision_recall(central_labels, central_scores, central_weights, 0.01),
                "5pct": topk_precision_recall(central_labels, central_scores, central_weights, 0.05),
            },
            "capture": {
                "1pct": capture_at_budget(central_gaps, central_scores, central_weights, 0.01),
                "5pct": capture_at_budget(central_gaps, central_scores, central_weights, 0.05),
            },
            "test_clients": client_report(
                central_labels, central_scores, central_clients, central_weights, central_gaps
            ),
        }
        _assert_close(stored["centralized"], expected_central, "centralized")
        return f"local own/cross-state/aggregate and centralized test metrics recomputed"

    def independent_retrain() -> str:
        if not retrain:
            return "skipped (not requested)"
        data = raw_data()
        config = _read_json(run / "run_config.json")
        params = {
            **DEFAULT_PARAMS,
            **(config.get("xgb_params") or {}),
            "seed": int(config["seed"]),
            "scale_pos_weight": float(config["pos_scale"]),
        }
        train = data["train"]
        audited_idx = np.flatnonzero(operational_audit_mask(train).to_numpy())
        labels = train["observed_positive_gap"].to_numpy(float)
        propensity = train["operational_selection_probability"].to_numpy(float)
        audited_clients = train.iloc[audited_idx]["client_id"].astype(str).to_numpy()
        quantile = float(config["ipw_clip_quantile"])
        dtest = xgb.DMatrix(data["x_test"])
        local_scores = pd.read_parquet(run / "local_scores_test.parquet")
        maximum = 0.0
        for state in CLIENTS:
            idx = audited_idx[audited_clients == state]
            model = xgb.train(
                params,
                xgb.DMatrix(
                    data["x_train"][idx], label=labels[idx],
                    weight=_clipped_ipw(propensity[idx], quantile),
                ),
                num_boost_round=int(config["rounds"]),
            )
            actual = model.predict(dtest)
            expected = local_scores[f"score_{state}"].to_numpy()
            diff = float(np.max(np.abs(actual - expected)))
            maximum = max(maximum, diff)
            assert np.allclose(actual, expected, atol=1e-6, rtol=0), (
                f"independent local_{state}/saved-score mismatch; max abs diff {diff:.9g}"
            )
            artifact = xgb.Booster(
                model_file=str(run / "models" / f"local_{state}.json")
            ).predict(dtest)
            artifact_diff = float(np.max(np.abs(actual - artifact)))
            maximum = max(maximum, artifact_diff)
            assert np.allclose(actual, artifact, atol=1e-6, rtol=0), (
                f"independent local_{state}/artifact mismatch; max abs diff {artifact_diff:.9g}"
            )
        central = xgb.train(
            params,
            xgb.DMatrix(
                data["x_train"][audited_idx], label=labels[audited_idx],
                weight=_clipped_ipw(propensity[audited_idx], quantile),
            ),
            num_boost_round=int(config["rounds"]),
        )
        actual = central.predict(dtest)
        expected = pd.read_parquet(run / "centralized_test_predictions.parquet")["score"].to_numpy()
        diff = float(np.max(np.abs(actual - expected)))
        maximum = max(maximum, diff)
        assert np.allclose(actual, expected, atol=1e-6, rtol=0), (
            f"independent centralized/saved-score mismatch; max abs diff {diff:.9g}"
        )
        artifact = xgb.Booster(model_file=str(run / "models" / "centralized.json")).predict(dtest)
        artifact_diff = float(np.max(np.abs(actual - artifact)))
        maximum = max(maximum, artifact_diff)
        assert np.allclose(actual, artifact, atol=1e-6, rtol=0), (
            f"independent centralized/artifact mismatch; max abs diff {artifact_diff:.9g}"
        )
        return f"six models independently retrained; max abs diff {maximum:.9g}"

    named_checks: list[tuple[str, Check]] = [
        ("artifacts_present", artifacts_present),
        ("manifest_checksums", manifest_checksums),
        ("phase_isolation", phase_isolation),
        ("contract_and_split_counts", contract_and_split_counts),
        ("training_rows_are_operational_audits", training_rows_are_operational_audits),
        ("labels_and_weights", labels_and_weights),
        ("local_isolation_and_counts", local_isolation_and_counts),
        ("no_leakage", no_leakage),
        ("model_artifacts", model_artifacts),
        ("models_reproduce_scores", models_reproduce_scores),
        ("metrics_recomputed", metrics_recomputed),
        ("independent_retrain", independent_retrain),
    ]
    for name, check in named_checks:
        record(name, check)
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    """Validate CLI arguments, always write the report, and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--tables", required=True)
    parser.add_argument("--out")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args(argv)
    report = validate_run(args.run_dir, args.tables, retrain=args.retrain)
    destination = Path(args.out) if args.out else Path(args.run_dir) / "validation_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['name']}: {check['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
