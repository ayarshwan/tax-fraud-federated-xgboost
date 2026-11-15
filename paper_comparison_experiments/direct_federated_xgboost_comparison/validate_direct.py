#!/usr/bin/env python3
"""Independently validate one completed Phase B2 Direct run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

try:
    from taxsyn_fl.clients import assign_clients
    from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
    from taxsyn_fl.encoding import encode_frame, fit_category_maps
    from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
    from taxsyn_fl.history import add_causal_history
    from taxsyn_fl.metrics import binary_metrics
except ModuleNotFoundError:  # Allow execution from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from taxsyn_fl.clients import assign_clients
    from taxsyn_fl.data import load_panel, operational_audit_mask, prospective_masks
    from taxsyn_fl.encoding import encode_frame, fit_category_maps
    from taxsyn_fl.features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
    from taxsyn_fl.history import add_causal_history
    from taxsyn_fl.metrics import binary_metrics


Check = Callable[[], str]
CLIENTS = ["CA", "FL", "IL", "NY", "TX"]
PREDICTION_COLUMNS = [
    "tax_unit_id", "tax_year", "state", "client_id", "latent_positive_gap",
    "true_tax_gap_amount", "panel_weight", "score",
]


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
    booster = model["learner"]["gradient_booster"]

    def find(value):
        if isinstance(value, dict):
            if isinstance(value.get("trees"), list):
                return len(value["trees"])
            for child in value.values():
                found = find(child)
                if found is not None:
                    return found
        return None

    count = find(booster)
    if count is None:
        raise AssertionError("cannot find tree list in XGBoost model JSON")
    return int(count)


def validate_run(run_dir: str | Path, tables_dir: str | Path) -> dict:
    """Collect all independent validation results for a Direct run."""
    run = Path(run_dir)
    tables = Path(tables_dir)
    checks: list[dict] = []
    prepared: dict = {}

    def record(name: str, check: Check) -> None:
        try:
            detail = check()
            checks.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001 - audit must collect every failure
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
            prepared.update(frame=frame, features=features, **splits)
        return prepared

    def artifacts_present() -> str:
        required = [
            "models/direct.json", "test_predictions.parquet",
            "direct_training_rows.parquet", "metrics.json", "direct_training.json",
            "data_contract.json", "run_config.json", "run_manifest.json",
        ]
        missing = [name for name in required if not (run / name).is_file()]
        if not (run / "logs").is_dir():
            missing.append("logs/")
        assert not missing, f"missing: {missing}"
        return f"all {len(required)} files and logs/ present"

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
        return f"verified {len(artifacts)} manifested artifacts"

    def phase_isolation() -> str:
        forbidden = [
            run / "models" / "student.json", run / "pseudo_targets.parquet",
            run / "teacher_scores.parquet", *sorted((run / "models").glob("teacher_fold*.json")),
        ]
        found = [str(path.relative_to(run)) for path in forbidden if path.exists()]
        assert not found, f"Phase B1 artifacts found: {found}"
        return "no Phase B1 artifacts mixed into the Direct run"

    def contract_and_split_counts() -> str:
        config = _read_json(run / "run_config.json")
        contract = config.get("contract")
        assert isinstance(contract, dict), "run_config contract missing"
        recorded = _read_json(run / "data_contract.json")
        assert recorded["contract_check"]["passed"] is True, "recorded contract check did not pass"
        data = raw_data()
        actual_rows = {name: len(data[name]) for name in ("train", "validation", "test")}
        expected_rows = contract.get(
            "rows", {"train": 400000, "validation": 100000, "test": 200000}
        )
        assert actual_rows == expected_rows, f"split rows {actual_rows} != {expected_rows}"
        features = data["features"]
        assert len(features) == int(contract["feature_count"]), "feature_count mismatch"
        assert feature_names_sha256(features) == contract["feature_names_sha256"], (
            "feature_names_sha256 mismatch"
        )
        assert key_sha256(data["train"]) == contract["train_keys_sha256"], (
            "train_keys_sha256 mismatch"
        )
        assert key_sha256(data["test"]) == contract["test_keys_sha256"], (
            "test_keys_sha256 mismatch"
        )
        clients = sorted(data["train"]["client_id"].astype(str).unique().tolist())
        assert clients == CLIENTS, f"clients are {clients}, expected {CLIENTS}"
        assert contract.get("clients") == CLIENTS, "contract clients are not exactly state5"
        return f"rows {actual_rows}; {len(features)} features; clients {clients}"

    def training_rows_are_operational_audits() -> str:
        train = raw_data()["train"]
        expected = train.loc[operational_audit_mask(train)].copy()
        actual = pd.read_parquet(run / "direct_training_rows.parquet")
        keys = ["tax_unit_id", "tax_year"]
        assert not actual.duplicated(keys).any(), "duplicate training keys"
        assert len(actual) == len(expected), (
            f"training rows {len(actual)} != audits {len(expected)}"
        )
        actual_keys = set(map(tuple, actual[keys].itertuples(index=False, name=None)))
        expected_keys = set(map(tuple, expected[keys].itertuples(index=False, name=None)))
        assert actual_keys == expected_keys, "training keys do not equal operational-audit keys"
        aligned = train.set_index(keys).reindex(pd.MultiIndex.from_frame(actual[keys]))
        assert operational_audit_mask(aligned).to_numpy(bool).all(), "unaudited row included"
        channel = aligned["selection_channel"].fillna("").astype(str).str.lower()
        assert not channel.str.contains("research|random").any(), "research/random row included"
        contract = _read_json(run / "run_config.json")["contract"]
        assert len(actual) == int(contract["audited_rows"]), "audited_rows contract mismatch"
        return f"exactly {len(actual)} unique operational audits"

    def labels_and_weights() -> str:
        train = raw_data()["train"]
        audited = train.loc[operational_audit_mask(train)].copy()
        actual = pd.read_parquet(run / "direct_training_rows.parquet")
        keys = ["tax_unit_id", "tax_year"]
        assert not actual.duplicated(keys).any(), "duplicate training keys"
        aligned = audited.set_index(keys).reindex(pd.MultiIndex.from_frame(actual[keys]))
        assert not aligned.isna().all(axis=1).any(), "non-audit key in training rows"
        labels = aligned["observed_positive_gap"].to_numpy(float)
        propensity = aligned["operational_selection_probability"].to_numpy(float)
        actual_propensity = actual["propensity"].to_numpy(float)
        assert np.array_equal(actual["observed_label"].to_numpy(float), labels), (
            "observed labels differ from raw labels"
        )
        assert np.isfinite(actual_propensity).all(), "non-finite propensity"
        assert ((actual_propensity > 0) & (actual_propensity <= 1)).all(), (
            "propensity outside (0,1]"
        )
        assert np.allclose(actual_propensity, propensity, atol=0, rtol=0), "propensity mismatch"
        all_propensity = audited["operational_selection_probability"].to_numpy(float)
        raw_weight = 1.0 / np.clip(all_propensity, 1e-6, 1.0)
        quantile = float(_read_json(run / "run_config.json")["ipw_clip_quantile"])
        cap = np.quantile(raw_weight, quantile)
        expected_by_key = pd.Series(
            np.minimum(raw_weight, cap),
            index=pd.MultiIndex.from_frame(audited[keys]),
        )
        expected_weight = expected_by_key.reindex(pd.MultiIndex.from_frame(actual[keys])).to_numpy()
        weight = actual["weight"].to_numpy(float)
        assert np.isfinite(weight).all(), "non-finite weight"
        assert np.allclose(weight, expected_weight, atol=1e-9, rtol=0), "IPW mismatch"
        positives = int(labels.sum())
        contract = _read_json(run / "run_config.json")["contract"]
        assert positives == int(contract["audited_positives"]), "audited_positives mismatch"
        return f"{len(actual)} labels/propensities/IPWs; {positives} positives"

    def no_leakage() -> str:
        features = raw_data()["features"]
        validate_predictors(features)
        bad = []
        for filename in ("direct_training_rows.parquet", "test_predictions.parquet"):
            columns = pd.read_parquet(run / filename).columns
            for column in columns:
                lowered = column.lower()
                forbidden = "latent" in lowered or "true_tax_gap" in lowered
                allowed = filename == "test_predictions.parquet" and column in {
                    "latent_positive_gap", "true_tax_gap_amount"
                }
                if forbidden and not allowed:
                    bad.append(f"{filename}:{column}")
        assert not bad, f"forbidden leakage columns: {bad}"
        return f"{len(features)} predictors validated; no forbidden artifact columns"

    def model_artifact() -> str:
        path = run / "models" / "direct.json"
        model = _read_json(path)
        learner = model["learner"]
        assert learner["objective"]["name"] == "binary:logistic", "wrong objective"
        config = _read_json(run / "run_config.json")
        scale = float(learner["objective"]["reg_loss_param"]["scale_pos_weight"])
        assert np.isclose(scale, float(config["pos_scale"]), atol=0, rtol=0), (
            "scale_pos_weight mismatch"
        )
        trees = _tree_count(model)
        assert trees == int(config["rounds"]), f"trees {trees} != rounds {config['rounds']}"
        digest = _sha256_file(path)
        training = _read_json(run / "direct_training.json")
        manifest = _read_json(run / "run_manifest.json")
        assert digest == training["model_sha256"], "direct_training model_sha256 mismatch"
        assert digest == manifest["artifacts"]["models/direct.json"]["sha256"], (
            "manifest model sha256 mismatch"
        )
        assert int(training["params"]["seed"]) == int(config["seed"]), "seed mismatch"
        return f"binary logistic model; {trees} trees; sha256 {digest[:12]}..."

    def model_reproduces_predictions() -> str:
        data = raw_data()
        train, test, features = data["train"], data["test"], data["features"]
        maps = fit_category_maps(train, features)
        x_test, _ = encode_frame(test, features, maps)
        predictions = pd.read_parquet(run / "test_predictions.parquet")
        keys = ["tax_unit_id", "tax_year"]
        assert test[keys].reset_index(drop=True).equals(
            predictions[keys].reset_index(drop=True)
        ), "reconstructed test keys differ in value or order"
        actual = xgb.Booster(model_file=str(run / "models" / "direct.json")).predict(
            xgb.DMatrix(x_test)
        )
        expected = predictions["score"].to_numpy(float)
        maximum = float(np.max(np.abs(actual - expected)))
        assert np.allclose(actual, expected, atol=1e-5, rtol=0), (
            f"model/score mismatch; max abs diff {maximum:.9g}"
        )
        return f"{len(actual)} predictions reproduced; max abs diff {maximum:.9g}"

    def predictions_and_metrics() -> str:
        predictions = pd.read_parquet(run / "test_predictions.parquet")
        assert list(predictions.columns) == PREDICTION_COLUMNS, (
            f"columns are {list(predictions.columns)}"
        )
        numeric = predictions.select_dtypes(include=[np.number])
        assert np.isfinite(numeric.to_numpy(float)).all(), "non-finite prediction value"
        years = set(pd.to_numeric(predictions["tax_year"]).astype(int))
        assert years and years <= {2024, 2025}, f"test years are {sorted(years)}"
        assert sorted(predictions["client_id"].astype(str).unique()) == CLIENTS, (
            "prediction clients are incomplete"
        )
        raw_test = raw_data()["test"]
        assert predictions["state"].astype(str).reset_index(drop=True).equals(
            raw_test["state"].astype(str).reset_index(drop=True)
        ), "prediction states differ from raw test rows"
        assert predictions["client_id"].astype(str).reset_index(drop=True).equals(
            raw_test["client_id"].astype(str).reset_index(drop=True)
        ), "prediction clients differ from raw test rows"
        metrics = _read_json(run / "metrics.json")
        labels = predictions["latent_positive_gap"].to_numpy(float)
        scores = predictions["score"].to_numpy(float)
        weights = predictions["panel_weight"].to_numpy(float)
        # The runner scored float32 predictions against int8 labels; recompute with the stored dtypes
        # so Brier arithmetic is bit-comparable (float64 casts differ by ~1e-8).
        recomputed = binary_metrics(
            predictions["latent_positive_gap"].to_numpy(),
            predictions["score"].to_numpy(),
            predictions["panel_weight"].to_numpy(),
        )
        for key in ("auprc", "auroc", "brier"):
            assert np.isclose(
                float(metrics["test_latent"][key]), recomputed[key], atol=1e-9, rtol=0
            ), f"test_latent.{key} mismatch"
        per = {}
        clients = predictions["client_id"].astype(str).to_numpy()
        for client in CLIENTS:
            selected = clients == client
            value = float(average_precision_score(
                labels[selected], scores[selected], sample_weight=weights[selected]
            ))
            per[client] = value
            stored = metrics["test_clients"]["by_client"][client]["auprc"]
            assert np.isclose(float(stored), value, atol=1e-9, rtol=0), (
                f"client {client} AUPRC mismatch"
            )
        values = np.array([per[client] for client in CLIENTS])
        summary = metrics["test_clients"]["auprc"]
        for key, value in (
            ("mean", values.mean()), ("worst", values.min()), ("std", values.std(ddof=0))
        ):
            assert np.isclose(float(summary[key]), value, atol=1e-9, rtol=0), (
                f"client AUPRC {key} mismatch"
            )
        return f"{len(predictions)} predictions and weighted metrics reproduced"

    def runtime_clean() -> str:
        job = _read_json(run / "direct_training.json")["job"]
        assert job["status"] == "ok", f"job status is {job['status']}"
        assert int(job["orphans_after_cleanup"]) == 0, "orphan processes remain"
        assert int(job["world"]) == 5, f"world is {job['world']}"
        processes = job["processes"]
        workers = [item for item in processes if str(item.get("role", "")).startswith("worker")]
        servers = [item for item in processes if item.get("role") == "server"]
        assert len(workers) == 5, f"found {len(workers)} workers"
        assert len(servers) == 1, f"found {len(servers)} servers"
        workers_clean = all(
            item.get("exit_code") == 0 and item.get("killed") is False
            for item in workers
        )
        assert workers_clean, (
            "worker exit/killed record is not clean"
        )
        server = servers[0]
        server_ok = server.get("exit_code") == 0 or (
            server.get("killed") is True and server.get("exit_code") in (-15, -9)
        )
        assert server_ok, "server exit/killed record is not an allowed cleanup"
        return "job ok; five clean workers; allowed server cleanup; zero orphans"

    def single_federated_job() -> str:
        manifest = _read_json(run / "run_manifest.json")
        job_keys = [key for key in manifest if key in {"job", "jobs"}]
        assert job_keys == ["job"], f"job records are {job_keys}"
        job = manifest["job"]
        assert isinstance(job, dict), "manifest job is not an object"
        training_job = _read_json(run / "direct_training.json")["job"]
        assert training_job["job_id"] == job["job_id"], "job_id mismatch"
        return f"one federated job: {job['job_id']}"

    named_checks: list[tuple[str, Check]] = [
        ("artifacts_present", artifacts_present),
        ("manifest_checksums", manifest_checksums),
        ("phase_isolation", phase_isolation),
        ("contract_and_split_counts", contract_and_split_counts),
        ("training_rows_are_operational_audits", training_rows_are_operational_audits),
        ("labels_and_weights", labels_and_weights),
        ("no_leakage", no_leakage),
        ("model_artifact", model_artifact),
        ("model_reproduces_predictions", model_reproduces_predictions),
        ("predictions_and_metrics", predictions_and_metrics),
        ("runtime_clean", runtime_clean),
        ("single_federated_job", single_federated_job),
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
    args = parser.parse_args(argv)
    report = validate_run(args.run_dir, args.tables)
    destination = Path(args.out) if args.out else Path(args.run_dir) / "validation_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['name']}: {check['detail']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
