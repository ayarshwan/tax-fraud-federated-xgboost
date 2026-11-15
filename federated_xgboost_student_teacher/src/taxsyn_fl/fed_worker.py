"""Entry point for one federated-XGBoost role, run as ``python -m taxsyn_fl.fed_worker spec.json``.

Roles
-----
``server``  XGBoost federated tracker (``xgboost.federated.run_federated_server``).
``worker``  one horizontal client: loads its own shard, trains through the federated
            communicator; rank 0 writes the global model.

Launched by :mod:`taxsyn_fl.fed_runtime` in a fresh interpreter (see that module for why).
"""

from __future__ import annotations

import inspect
import json
import sys

import numpy as np


def _server(spec: dict) -> None:
    import xgboost.federated as xgb_federated

    tls = spec.get("tls")
    kwargs: dict = {}
    if tls:
        kwargs = dict(
            server_key_path=tls["server_key"],
            server_cert_path=tls["server_cert"],
            client_cert_path=tls["client_cert"],
        )
    supported = inspect.signature(xgb_federated.run_federated_server).parameters
    if "timeout" in supported:
        kwargs["timeout"] = int(spec.get("tracker_timeout", 300))
    if "blocking" in supported:
        kwargs["blocking"] = True
    xgb_federated.run_federated_server(spec["world"], spec["port"], **kwargs)


def _worker(spec: dict) -> None:
    import xgboost as xgb
    import xgboost.collective as xgb_collective

    d = np.load(spec["shard"])
    X, y = d["X"], d["y"]
    w = d["w"] if "w" in d.files else None
    dm = xgb.DMatrix(X, label=y, weight=w)
    env = {
        "dmlc_communicator": "federated",
        "federated_server_address": f"localhost:{spec['port']}",
        "federated_world_size": spec["world"],
        "federated_rank": spec["rank"],
    }
    tls = spec.get("tls")
    if tls:
        env.update(
            {
                "federated_server_cert_path": tls["server_cert"],
                "federated_client_key_path": tls["client_key"],
                "federated_client_cert_path": tls["client_cert"],
            }
        )
    with xgb_collective.CommunicatorContext(**env):
        bst = xgb.train(spec["params"], dm, num_boost_round=spec["rounds"])
        if xgb_collective.get_rank() == 0:
            bst.save_model(spec["model_path"])


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], encoding="utf-8") as fh:
        spec = json.load(fh)
    {"server": _server, "worker": _worker}[spec["role"]](spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
