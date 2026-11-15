"""CF-FSD plumbing end to end on a tiny synthetic release.

The *federated trainer* is replaced by a pooled-xgboost test double (a standard xgboost wheel
has no federated plugin); everything else -- data contract, history features, balanced folds,
teacher cross-fitting, pseudo-targets, student, metrics, artifacts, manifest -- is the real code.
The real federated path is covered by tests/test_federated_smoke.py (skipped without the plugin).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import taxsyn_fl.pipeline as pl
from taxsyn_fl.config import ReleaseExpect, RunConfig
from taxsyn_fl.fed_runtime import JobInfo
from taxsyn_fl.features import FULL54

STATES = ["CA", "FL", "IL", "NY", "TX"]
YEARS = list(range(2019, 2026))


def _make_release(root: Path, n_units=1500, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    shard = root / "shard=000"
    tables = shard / "tables"
    tables.mkdir(parents=True)
    unit = np.repeat([f"T{i:05d}" for i in range(n_units)], len(YEARS))
    year = np.tile(YEARS, n_units)
    state = np.repeat(rng.choice(STATES, n_units), len(YEARS))
    n = len(unit)
    flat = {"tax_unit_id": unit, "tax_year": year, "panel_weight": rng.uniform(0.5, 2.0, n)}
    for c in FULL54:
        if c in flat:
            continue
        flat[c] = rng.normal(size=n)
    flat["state"] = state
    flat["filing_status"] = rng.choice(["single", "joint"], n)
    flat["reported_filing_status"] = rng.choice(["single", "joint"], n)
    flat = pd.DataFrame(flat)
    risk = 1 / (1 + np.exp(-(1.5 * flat["reported_wages"].to_numpy() - 3.2)))
    gap_pos = rng.random(n) < risk
    latent = pd.DataFrame(
        {
            "tax_unit_id": unit,
            "tax_year": year,
            "true_tax_gap_amount": np.where(gap_pos, rng.uniform(100, 1000, n), 0.0),
        }
    )
    prob = np.clip(0.02 + 0.3 * risk, 0, 1)
    sel = rng.random(n) < prob
    obs = pd.DataFrame(
        {
            "tax_unit_id": unit,
            "tax_year": year,
            "audit_selected": sel,
            "selection_channel": np.where(sel, "operational_risk", "not_selected"),
            "operational_selection_probability": prob,
            "observed_tax_gap_amount": np.where(sel & gap_pos, latent["true_tax_gap_amount"], np.nan),
            "observed_issue_detected": np.where(sel & gap_pos, "true", None),
        }
    )
    flat.to_parquet(tables / "flat_features.parquet")
    latent.to_parquet(tables / "labels_latent.parquet")
    obs.to_parquet(tables / "labels_observed.parquet")
    (shard / "manifest.json").write_text(
        json.dumps(
            {
                "release_id": "release_synthetic_test",
                "release_hash": "h",
                "tax_unit_count": n_units,
                "states": STATES,
                "years": YEARS,
                "authoritative_release": False,
                "validation": {"passed": True},
            }
        )
    )
    return tables


def _pooled_trainer(calls):
    def fake(client_arrays, params, rounds, out_model, tls=None, timeout=300, log_dir=None):
        X = np.vstack([c[0] for c in client_arrays])
        y = np.concatenate([c[1] for c in client_arrays])
        w = None if client_arrays[0][2] is None else np.concatenate([c[2] for c in client_arrays])
        p = {**params, "nthread": 1}
        bst = xgb.train(p, xgb.DMatrix(X, label=y, weight=w), num_boost_round=rounds)
        Path(out_model).parent.mkdir(parents=True, exist_ok=True)
        bst.save_model(str(out_model))
        calls.append({"clients": len(client_arrays), "rows": len(y)})
        return bst, JobInfo(
            job_id="test-double", port=0, world=len(client_arrays), started_utc="-", status="ok"
        )

    return fake


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rel")
    tables = _make_release(root)
    calls: list = []
    mp = pytest.MonkeyPatch()
    mp.setattr(pl, "train_federated_job", _pooled_trainer(calls))
    cfg = RunConfig(
        run_name="e2e", tables=str(tables), folds=3, teacher_rounds=8, student_rounds=8, seed=11,
        release=ReleaseExpect(
            release_id="release_synthetic_test", tax_units=1500, rows=1500 * 7, states=STATES, years=YEARS
        ),
    )
    out = tmp_path_factory.mktemp("out")
    metrics = pl.run_cf_fsd_config(cfg, out)
    yield out, metrics, calls, cfg
    mp.undo()


def test_k_teachers_then_student_all_run_in_sequence(run):
    out, _, calls, cfg = run
    assert len(calls) == cfg.folds + 1  # K teacher jobs + 1 student job
    assert calls[-1]["rows"] == 4 * 1500  # student sees the full training population
    assert calls[-1]["clients"] == 5  # ...across all five state clients
    assert all(c["rows"] < 4 * 1500 for c in calls[:-1])  # teachers see audited rows only
    for f in range(cfg.folds):
        assert (out / "models" / f"teacher_fold{f}.json").exists()
    assert (out / "models" / "student.json").exists()


def test_pseudo_target_table_is_traceable_and_leak_free(run):
    out, _, _, cfg = run
    pt = pd.read_parquet(out / "pseudo_targets.parquet")
    ts = pd.read_parquet(out / "teacher_scores.parquet")
    assert {
        "tax_unit_id", "tax_year", "state", "audited", "audit_fold", "base_score",
        "observed_label", "propensity", "pseudo_target",
    } <= set(pt.columns)
    un = ~pt.audited
    assert pt.loc[un, "observed_label"].isna().all() and pt.loc[un, "audit_fold"].eq(-1).all()
    assert pt["pseudo_target"].between(0, 1).all()
    # audited rows: base score equals the score of the one teacher that excluded their fold
    a = pt[pt.audited]
    legal = np.array([ts[f"teacher_fold{f}"].to_numpy()[i] for i, f in zip(a.index, a.audit_fold)])
    assert np.allclose(a.base_score.to_numpy(), legal, atol=1e-6)
    # unaudited rows: base score equals the mean of all teachers
    mean_t = ts[[f"teacher_fold{f}" for f in range(cfg.folds)]].mean(axis=1)
    assert np.allclose(pt.loc[un, "base_score"], mean_t[un], atol=1e-5)


def test_teacher_records_show_excluded_fold_and_checksums(run):
    out, *_ = run
    recs = json.loads((out / "teachers.json").read_text())
    total = recs[0]["training_audited_rows"] + recs[0]["held_out_audited_rows"]
    for r in recs:
        assert r["held_out_fold_excluded"] == r["fold"] and len(r["sha256"]) == 64
        assert r["training_audited_rows"] + r["held_out_audited_rows"] == total


def test_metrics_and_per_state_report(run):
    _, m, *_ = run
    assert 0 < m["test_latent"]["auprc"] <= 1 and 0 <= m["test_latent"]["auroc"] <= 1
    cl = m["test_clients"]
    assert set(cl["by_client"]) == set(STATES)
    for k in ("auprc", "auroc", "brier"):
        assert {"mean", "worst", "std"} <= set(cl[k])
    assert {"precision", "recall", "f1"} <= set(m["test_topk"]["5pct"])


def test_manifest_has_provenance_and_valid_checksums(run):
    from taxsyn_fl.manifest import sha256_file

    out, *_ = run
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["global_model"] == "models/student.json" and man["config_sha256"]
    assert man["data_contract"]["release_id"] == "release_synthetic_test"
    assert "xgboost" in man["environment"] and "xgboost_USE_FEDERATED" in man["environment"]
    for rel, rec in man["artifacts"].items():
        assert sha256_file(out / rel) == rec["sha256"]
    assert {"models/student.json", "pseudo_targets.parquet", "test_predictions.parquet"} <= set(
        man["artifacts"]
    )


def test_rerun_with_same_config_is_deterministic(run, tmp_path):
    out, m1, _, cfg = run
    mp = pytest.MonkeyPatch()
    mp.setattr(pl, "train_federated_job", _pooled_trainer([]))
    try:
        m2 = pl.run_cf_fsd_config(cfg, tmp_path)
    finally:
        mp.undo()
    p1 = pd.read_parquet(out / "pseudo_targets.parquet").pseudo_target.to_numpy()
    p2 = pd.read_parquet(tmp_path / "pseudo_targets.parquet").pseudo_target.to_numpy()
    assert np.allclose(p1, p2, atol=1e-6)
    assert abs(m1["test_latent"]["auprc"] - m2["test_latent"]["auprc"]) < 1e-6
