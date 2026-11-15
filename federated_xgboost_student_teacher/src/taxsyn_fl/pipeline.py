from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .clients import assign_clients
from .config import RunConfig, verify_release
from .crossfit import assemble_base_scores, teacher_training_rows
from .data import load_panel, operational_audit_mask, prospective_masks
from .encoding import encode_frame, fit_category_maps
from .features import FULL54, MONETARY_FOR_DELTAS, validate_predictors
from .federated_xgb import train_federated_job
from .folds import balanced_audit_folds
from .history import add_causal_history
from .manifest import environment_record, sha256_file, write_manifest
from .metrics import binary_metrics, capture_at_budget, client_report, topk_precision_recall
from .pseudo import corrected_pseudo_target

DEFAULT_PARAMS = {
    "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
    "max_depth": 6, "eta": 0.05, "subsample": 0.9, "colsample_bytree": 0.9,
    "min_child_weight": 2.0, "lambda": 1.0, "nthread": 2, "seed": 20260819,
}
STUDENT_PARAMS = dict(DEFAULT_PARAMS, objective="reg:squarederror", eval_metric="rmse")


def _make_arrays(X, y, w, clients):
    out = []
    for c in sorted(pd.unique(clients)):
        m = np.asarray(clients == c)
        out.append((X[m], np.asarray(y)[m], None if w is None else np.asarray(w)[m]))
    return out


def clipped_inverse_propensity(pi: np.ndarray, q: float) -> np.ndarray:
    """Historical teacher weight: 1/clip(pi, 1e-6, 1), capped at its own q-quantile."""
    w = 1 / np.clip(np.asarray(pi, float), 1e-6, 1)
    return np.minimum(w, np.quantile(w, q))


def _client_stats(clients: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for c in sorted(set(clients.tolist())):
        m = clients == c
        out[str(c)] = {
            "rows": int(m.sum()),
            "positives": int(y[m].sum()),
            "negatives": int((1 - y[m]).sum()),
        }
    return out


def run_cf_fsd_config(cfg: RunConfig, out_dir: str | Path) -> dict:
    """CF-FSD end to end: federated teachers -> cross-fitted base score -> pseudo-target ->
    federated student (the global model).  Every FL training is a *real* XGBoost federated job."""
    t_run = time.perf_counter()
    out = Path(out_dir)
    for sub in ("models", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "run_config.json").write_text(json.dumps(cfg.to_json(), indent=2), encoding="utf-8")
    timings: dict[str, float] = {}

    # ---- data contract ------------------------------------------------------------------
    t = time.perf_counter()
    df = load_panel(cfg.tables)
    contract = verify_release(cfg.tables, cfg.release, len(df))
    df, cols = add_causal_history(df, FULL54, MONETARY_FOR_DELTAS)
    validate_predictors(cols)
    masks = prospective_masks(df)
    train = df.loc[masks["train"]].copy()
    val = df.loc[masks["validation"]].copy()
    test = df.loc[masks["test"]].copy()
    for x in (train, val, test):
        x["client_id"] = assign_clients(x, cfg.topology)
    maps = fit_category_maps(train, cols)
    Xtr, _ = encode_frame(train, cols, maps)
    Xva, _ = encode_frame(val, cols, maps)
    Xte, _ = encode_frame(test, cols, maps)
    audit = operational_audit_mask(train).to_numpy()
    aud = train.loc[audit].copy().reset_index(drop=True)
    aud["client_id"] = train.loc[audit, "client_id"].to_numpy()
    aud["fold"] = balanced_audit_folds(
        aud, "client_id", "observed_positive_gap", n_folds=cfg.folds, seed=cfg.seed
    )
    aud_global_idx = np.flatnonzero(audit)
    ytr_obs = train["observed_positive_gap"].to_numpy(float)
    pi = train["operational_selection_probability"].fillna(0).to_numpy(float)
    contract.update(
        {
            "topology": cfg.topology,
            "feature_count": len(cols),
            "split_years": {"train": "2019-2022", "validation": "2023", "test": "2024-2025"},
            "rows": {"train": len(train), "validation": len(val), "test": len(test)},
            # evaluator-only: reported for the record, never used to train
            "latent_positive_prevalence": {
                k: float(v.latent_positive_gap.mean())
                for k, v in (("train", train), ("validation", val), ("test", test))
            },
            "operational_audits_train": int(audit.sum()),
            "operational_audit_positives_train": int(ytr_obs[audit].sum()),
            "operational_audit_by_client": _client_stats(
                aud["client_id"].to_numpy(), aud["observed_positive_gap"].to_numpy()
            ),
            "clients": sorted(train["client_id"].unique().tolist()),
        }
    )
    (out / "data_contract.json").write_text(json.dumps(contract, indent=2, default=str), encoding="utf-8")
    timings["data_s"] = time.perf_counter() - t

    # ---- federated teachers (K cross-fit folds) -------------------------------------------
    tparams = {
        **DEFAULT_PARAMS, **cfg.xgb_params, "seed": cfg.seed,
        "scale_pos_weight": float(cfg.teacher_pos_scale),
    }
    sparams = {**STUDENT_PARAMS, **cfg.xgb_params, "seed": cfg.seed}
    dtrain_all = xgb.DMatrix(Xtr)
    teacher_preds = []
    teacher_records = []
    t = time.perf_counter()
    for f in range(cfg.folds):
        t_f = time.perf_counter()
        idx = teacher_training_rows(aud_global_idx, aud["fold"].to_numpy(), f)
        held = aud_global_idx[aud["fold"].to_numpy() == f]
        assert np.intersect1d(idx, held).size == 0
        w = clipped_inverse_propensity(pi[idx], cfg.ipw_clip_quantile)
        model_path = out / "models" / f"teacher_fold{f}.json"
        bst, job = train_federated_job(
            _make_arrays(Xtr[idx], ytr_obs[idx], w, train["client_id"].to_numpy()[idx]),
            tparams, cfg.teacher_rounds, model_path,
            tls=cfg.tls, timeout=cfg.job_timeout, log_dir=out / "logs",
        )
        # The parent runs OpenMP between federated jobs -- this is exactly the situation that
        # used to deadlock fork()ed workers; the runtime launches fresh interpreters instead.
        teacher_preds.append(bst.predict(dtrain_all))
        teacher_records.append(
            {
                "fold": f,
                "clients": _client_stats(train["client_id"].to_numpy()[idx], ytr_obs[idx]),
                "training_audited_rows": int(len(idx)),
                "held_out_audited_rows": int(len(held)),
                "held_out_fold_excluded": f,
                "rounds": cfg.teacher_rounds,
                "params": tparams,
                "ipw_clip_quantile": cfg.ipw_clip_quantile,
                "seed": cfg.seed,
                "seconds": round(time.perf_counter() - t_f, 2),
                "artifact": str(model_path.relative_to(out)).replace("\\", "/"),
                "sha256": sha256_file(model_path),
                "job": job.to_json(),
            }
        )
    timings["teachers_s"] = time.perf_counter() - t

    # ---- cross-fitted base score + pseudo target --------------------------------------------
    P = np.vstack(teacher_preds)
    base, _oof = assemble_base_scores(P, aud_global_idx, aud["fold"].to_numpy())
    pseudo = corrected_pseudo_target(
        base, audit, ytr_obs, pi,
        alpha=cfg.alpha, clip_q=cfg.pseudo_clip_quantile, normalize=cfg.pseudo_normalize,
    )
    fold_col = np.full(len(train), -1, dtype=np.int16)
    fold_col[aud_global_idx] = aud["fold"].to_numpy()
    teacher_df = pd.DataFrame(
        {"tax_unit_id": train["tax_unit_id"].to_numpy(), "tax_year": train["tax_year"].to_numpy()}
    )
    for f in range(cfg.folds):
        teacher_df[f"teacher_fold{f}"] = P[f].astype("float32")
    teacher_df["base_score"] = base.astype("float32")
    teacher_df.to_parquet(out / "teacher_scores.parquet", index=False)
    pt = pd.DataFrame(
        {
            "tax_unit_id": train["tax_unit_id"].to_numpy(),
            "tax_year": train["tax_year"].to_numpy(),
            "state": train["state"].astype(str).to_numpy(),
            "client_id": train["client_id"].astype(str).to_numpy(),
            "audited": audit,
            "audit_fold": fold_col,
            "base_score": base,
            "observed_label": np.where(audit, ytr_obs, np.nan),  # unaudited rows: no observed label
            "propensity": np.where(audit, pi, np.nan),
            "pseudo_target": pseudo,
        }
    )
    pt.to_parquet(out / "pseudo_targets.parquet", index=False)
    assert np.allclose(pt.loc[~pt.audited, "pseudo_target"], pt.loc[~pt.audited, "base_score"].clip(0, 1))

    # ---- federated student = the global model G_XGB_CF_FSD ----------------------------------
    t = time.perf_counter()
    student_path = out / "models" / "student.json"
    student, sjob = train_federated_job(
        _make_arrays(Xtr, pseudo, train["panel_weight"].to_numpy(float), train["client_id"].to_numpy()),
        sparams, cfg.student_rounds, student_path,
        tls=cfg.tls, timeout=cfg.job_timeout, log_dir=out / "logs",
    )
    timings["student_s"] = time.perf_counter() - t
    pv = student.predict(xgb.DMatrix(Xva))
    pte = student.predict(xgb.DMatrix(Xte))

    # ---- evaluation (latent truth is evaluator-only) ----------------------------------------
    yl = test["latent_positive_gap"].to_numpy()
    wt = test["panel_weight"].to_numpy(float)
    gap = test["true_tax_gap_amount"].to_numpy(float)
    metrics = {
        "config_sha256": cfg.sha256(),
        "validation_latent": binary_metrics(val["latent_positive_gap"], pv, val["panel_weight"]),
        "test_latent": binary_metrics(yl, pte, wt),
        "test_topk": {
            "1pct": topk_precision_recall(yl, pte, wt, 0.01),
            "5pct": topk_precision_recall(yl, pte, wt, 0.05),
        },
        "capture": {
            "1pct": capture_at_budget(gap, pte, wt, 0.01),
            "5pct": capture_at_budget(gap, pte, wt, 0.05),
        },
        "test_clients": client_report(yl, pte, test["client_id"].to_numpy(), wt, gap),
    }
    pd.DataFrame(
        {
            "tax_unit_id": test["tax_unit_id"].to_numpy(),
            "tax_year": test["tax_year"].to_numpy(),
            "state": test["state"].astype(str).to_numpy(),
            "client_id": test["client_id"].to_numpy(),
            "latent_positive_gap": yl,
            "true_tax_gap_amount": gap,
            "panel_weight": wt,
            "score": pte,
        }
    ).to_parquet(out / "test_predictions.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "teachers.json").write_text(json.dumps(teacher_records, indent=2), encoding="utf-8")
    timings["total_s"] = time.perf_counter() - t_run
    write_manifest(
        out,
        {
            "method": "CF-FSD (cross-fitted federated selective distillation)",
            "global_model": "models/student.json",
            "config": cfg.to_json(),
            "config_sha256": cfg.sha256(),
            "environment": environment_record(),
            "data_contract": contract,
            "student_job": sjob.to_json(),
            "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
            "leakage_guards": [
                "teacher f trains only on audited rows with audit_fold != f (asserted)",
                "audited rows take strict out-of-fold teacher f score (assemble_base_scores)",
                "unaudited rows take the mean of K teachers",
                "latent labels used only in evaluation",
            ],
        },
        [out / "models" / f"teacher_fold{f}.json" for f in range(cfg.folds)]
        + [
            student_path, out / "teacher_scores.parquet", out / "pseudo_targets.parquet",
            out / "test_predictions.parquet", out / "metrics.json", out / "teachers.json",
            out / "data_contract.json", out / "run_config.json",
        ],
    )
    return metrics


def run_cf_fsd(
    tables_root, out_dir, *, topology="state5", n_folds=5, teacher_rounds=160, student_rounds=160,
    alpha=0.05, teacher_pos_scale=1.0, tls=None, seed=20260819, timeout=900.0,
):
    """Backward-compatible entry point (historical signature) over :func:`run_cf_fsd_config`."""
    cfg = RunConfig(
        run_name=Path(out_dir).name, tables=str(tables_root), topology=topology, seed=seed,
        folds=n_folds, teacher_rounds=teacher_rounds, teacher_pos_scale=teacher_pos_scale,
        student_rounds=student_rounds, alpha=alpha, job_timeout=timeout, tls=tls,
    )
    return run_cf_fsd_config(cfg, out_dir)
