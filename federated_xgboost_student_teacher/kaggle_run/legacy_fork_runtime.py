# VERBATIM copy of the historical fork-based runtime (commit 2950f47, fl/src/taxsyn_fl/federated_xgb.py).
# Kept ONLY for the Kaggle "historical hang check" experiment. Do not import from production code.
from __future__ import annotations
import json, multiprocessing as mp, os, socket, tempfile, time
from pathlib import Path
import numpy as np
import xgboost as xgb
import xgboost.federated as xgb_federated
import xgboost.collective as xgb_collective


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


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p=s.getsockname()[1]; s.close(); return p

def _server(port, world, tls):
    kwargs = {}
    if tls:
        kwargs = dict(server_key_path=tls["server_key"], server_cert_path=tls["server_cert"], client_cert_path=tls["client_cert"])
    xgb_federated.run_federated_server(world, port, **kwargs)

def _worker(rank, world, port, shard_path, params, rounds, model_path, tls):
    d = np.load(shard_path)
    X, y = d["X"], d["y"]
    w = d["w"] if "w" in d.files else None
    dm = xgb.DMatrix(X, label=y, weight=w)
    env = {
        "dmlc_communicator": "federated",
        "federated_server_address": f"localhost:{port}",
        "federated_world_size": world,
        "federated_rank": rank,
    }
    if tls:
        env.update({
            "federated_server_cert_path": tls["server_cert"],
            "federated_client_key_path": tls["client_key"],
            "federated_client_cert_path": tls["client_cert"],
        })
    with xgb_collective.CommunicatorContext(**env):
        bst = xgb.train(params, dm, num_boost_round=rounds)
        if xgb_collective.get_rank() == 0:
            bst.save_model(model_path)

def _train_federated_once(client_arrays, params, rounds, out_model, tls, timeout):
    world = len(client_arrays); port = _free_port()
    with tempfile.TemporaryDirectory(prefix="taxsyn_fedxgb_") as td:
        shards=[]
        for i,(X,y,w) in enumerate(client_arrays):
            p=os.path.join(td,f"client_{i}.npz")
            if w is None: np.savez_compressed(p,X=X,y=y)
            else: np.savez_compressed(p,X=X,y=y,w=w)
            shards.append(p)
        server=mp.Process(target=_server,args=(port,world,tls)); server.start(); time.sleep(.75)
        if not server.is_alive():
            raise RuntimeError("Federated tracker failed to start")
        workers=[]
        try:
            for rank,p in enumerate(shards):
                proc=mp.Process(target=_worker,args=(rank,world,port,p,params,rounds,out_model,tls)); proc.start(); workers.append(proc)
            for p in workers:
                p.join(timeout)
                if p.is_alive():
                    raise TimeoutError("Federated worker timed out")
                if p.exitcode != 0:
                    raise RuntimeError(f"Federated worker exited {p.exitcode}")
        finally:
            # On any failure path some workers may still be alive (e.g. the loop above raises on
            # the first stuck worker, leaving later ranks running); terminate and reap every
            # process here so a failed attempt never leaves orphaned workers/tracker behind to
            # contend for ports/sockets with the next attempt or the next sequential fold.
            for p in workers:
                if p.is_alive():
                    p.terminate()
                p.join(5)
            if server.is_alive():
                server.terminate()
            server.join(10)
    return xgb.Booster(model_file=out_model)


def train_federated(
    client_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    params: dict,
    rounds: int,
    out_model: str | Path,
    tls=None,
    timeout=300,
    retries: int = 2,
    retry_cooldown: float = 3.0,
):
    """Actual XGBoost federated communicator training over horizontal client shards.

    XGBoost's federated communicator is an experimental transport. In practice a single
    isolated call is reliable, but a rendezvous between the tracker and every worker can
    occasionally hang instead of erroring when several federated trainings run back-to-back
    in one process (as ``pipeline.run_cf_fsd``'s per-fold teacher loop does) — most often on
    the second or later call, apparently due to WSL2/virtualized-network flakiness in the
    handshake rather than anything about the data or parameters. ``timeout`` bounds how long a
    stuck attempt is given before it is torn down and retried; ``retries`` bounds how many
    extra attempts are made (0 disables retrying). This does not mask a real, deterministic
    failure: a bad predictor/config error surfaces as a non-timeout ``RuntimeError`` from the
    worker's own exit code and is not retried.
    """
    if not federated_capability_available():
        raise RuntimeError(
            "Installed xgboost was built with USE_FEDERATED=False, so the federated "
            "communicator is unavailable (this is the default for the PyPI Windows wheel "
            "and for a plain 'pip install xgboost' on most platforms). Rebuild xgboost from "
            "source with -DPLUGIN_FEDERATED=ON (requires gRPC/protobuf), or run on a machine "
            "with a federated-enabled build. See docs/SECURITY.md and the Environment section "
            "of README.md for details. xgb.build_info() = " + repr(xgb.build_info())
        )
    out_model = str(out_model)
    attempt = 0
    while True:
        try:
            return _train_federated_once(client_arrays, params, rounds, out_model, tls, timeout)
        except TimeoutError:
            if attempt >= retries:
                raise
            attempt += 1
            time.sleep(retry_cooldown * attempt)
