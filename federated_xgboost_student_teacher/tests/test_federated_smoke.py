from pathlib import Path
import numpy as np
import pytest
import xgboost as xgb
import psutil

from taxsyn_fl.federated_xgb import (
    federated_capability_available,
    train_federated,
    train_federated_job,
)

requires_federated = pytest.mark.skipif(
    not federated_capability_available(),
    reason=(
        "Installed xgboost lacks USE_FEDERATED support (the default for the PyPI Windows "
        "wheel). Rebuild xgboost with -DPLUGIN_FEDERATED=ON to run this test; see "
        "docs/SECURITY.md."
    ),
)


@requires_federated
def test_federated_xgb_smoke(tmp_path: Path):
    rng = np.random.default_rng(0)
    clients = []
    for k in range(2):
        X = rng.normal(size=(30, 4)).astype("float32")
        y = (X[:, 0] + 0.2 * X[:, 1] > 0).astype("float32")
        clients.append((X, y, None))
    model = train_federated(
        clients,
        {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 2, "eta": 0.3, "nthread": 1, "seed": 0},
        3,
        tmp_path / "m.json",
        timeout=60,
    )
    assert (tmp_path / "m.json").exists()


def test_train_federated_raises_clean_error_without_capability(tmp_path: Path, monkeypatch):
    """Without the compiled plugin, the caller gets one diagnosable RuntimeError, not a
    subprocess stack trace from the XGBoost C API."""
    if federated_capability_available():
        pytest.skip("this environment's xgboost build does support federated training")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 3)).astype("float32")
    y = (X[:, 0] > 0).astype("float32")
    with pytest.raises(RuntimeError, match="USE_FEDERATED"):
        train_federated([(X, y, None)], {"objective": "binary:logistic", "nthread": 1}, 2, tmp_path / "m.json")


@requires_federated
def test_sequential_federated_jobs_do_not_hang_and_leave_no_processes(tmp_path: Path):
    """The CF-FSD shape: K teacher jobs + a student job back-to-back, with the parent running
    ``Booster.predict`` (OpenMP) between jobs -- the exact situation that deadlocked fork()ed
    workers.  Every job must finish inside its timeout and leave zero live processes."""
    rng = np.random.default_rng(0)
    params = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 3, "eta": 0.3,
              "nthread": 2, "seed": 0}
    Xp = rng.normal(size=(2000, 8)).astype("float32")
    pids = []
    for k in range(6):
        clients = []
        for _ in range(3):
            X = rng.normal(size=(800, 8)).astype("float32")
            y = (X[:, 0] + 0.3 * X[:, 1] + rng.normal(0, 0.5, 800) > 0).astype("float32")
            clients.append((X, y, None))
        bst, info = train_federated_job(clients, params, 8, tmp_path / f"m{k}.json", timeout=120,
                                        log_dir=tmp_path / "logs")
        assert info.status == "ok" and info.orphans_after_cleanup == 0
        pids += [p.pid for p in info.procs]
        bst.predict(xgb.DMatrix(Xp))  # parent-side OpenMP work between jobs
    assert [p for p in pids if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE] == []
