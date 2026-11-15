from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from .fed_runtime import FederatedJobTimeout, JobInfo, free_port, run_federated_job


def federated_capability_available() -> bool:
    """Whether the installed xgboost was compiled with the federated-learning plugin.

    The standard PyPI/Windows wheels ship with ``USE_FEDERATED=False``; the federated
    communicator (``xgboost.federated.run_federated_server``) then fails at the C API
    layer with "XGBoost is not compiled with federated learning support" instead of
    a clean Python-level error. Callers should check this before spawning worker
    processes so the failure is diagnosable in one line.
    """
    try:
        return bool(xgb.build_info().get("USE_FEDERATED", False))
    except Exception:
        return False


def _require_capability() -> None:
    if not federated_capability_available():
        raise RuntimeError(
            "Installed xgboost was built with USE_FEDERATED=False, so the federated "
            "communicator is unavailable (this is the default for the PyPI Windows wheel). "
            "Use a Linux host/WSL2 with the manylinux wheel (USE_FEDERATED=True) or rebuild "
            "xgboost from source with -DPLUGIN_FEDERATED=ON. See docs/SECURITY.md and the "
            "Environment section of README.md. xgb.build_info() = " + repr(xgb.build_info())
        )


def train_federated_job(
    client_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    params: dict,
    rounds: int,
    out_model: str | Path,
    tls=None,
    timeout: float = 300,
    log_dir: str | Path | None = None,
) -> tuple[xgb.Booster, JobInfo]:
    """One real XGBoost federated-communicator training over horizontal client shards.

    Starts a tracker and ``len(client_arrays)`` workers as independent interpreters, waits for
    them, and only returns once every process is verified dead (``JobInfo.orphans_after_cleanup
    == 0``).  Raises ``FederatedJobTimeout`` / ``FederatedJobError`` after killing everything.
    """
    _require_capability()
    out_model = str(Path(out_model).resolve())
    Path(out_model).parent.mkdir(parents=True, exist_ok=True)
    world = len(client_arrays)
    port = free_port()
    with tempfile.TemporaryDirectory(prefix="taxsyn_fedxgb_") as td:
        shards = []
        for i, (X, y, w) in enumerate(client_arrays):
            p = os.path.join(td, f"client_{i}.npz")
            if w is None:
                np.savez_compressed(p, X=X, y=y)
            else:
                np.savez_compressed(p, X=X, y=y, w=w)
            shards.append(p)
        server_spec = {
            "role": "server",
            "world": world,
            "port": port,
            "tls": tls,
            "tracker_timeout": int(timeout),
        }
        worker_specs = [
            {
                "role": "worker",
                "rank": rank,
                "world": world,
                "port": port,
                "shard": shard,
                "params": params,
                "rounds": int(rounds),
                "model_path": out_model,
                "tls": tls,
            }
            for rank, shard in enumerate(shards)
        ]
        info = run_federated_job(
            server_spec=server_spec, worker_specs=worker_specs, timeout=timeout, log_dir=log_dir
        )
    return xgb.Booster(model_file=out_model), info


def train_federated(
    client_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    params: dict,
    rounds: int,
    out_model: str | Path,
    tls=None,
    timeout=300,
    retries: int = 0,
    retry_cooldown: float = 3.0,
    log_dir: str | Path | None = None,
):
    """Backward-compatible wrapper returning only the Booster.

    ``retries`` re-runs a job that *timed out* (never one that errored).  It is a mitigation
    for environmental flakiness only; the sequential-job hang is addressed by the runtime
    itself (see ``fed_runtime``), so the default is 0 -- a timeout should be loud.
    """
    attempt = 0
    while True:
        try:
            return train_federated_job(
                client_arrays, params, rounds, out_model, tls=tls, timeout=timeout, log_dir=log_dir
            )[0]
        except FederatedJobTimeout:
            if attempt >= retries:
                raise
            attempt += 1
            time.sleep(retry_cooldown * attempt)
