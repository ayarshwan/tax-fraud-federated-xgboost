#!/usr/bin/env python3
"""Compare historical fork and repaired federated runtimes in isolated trials."""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

VARIANTS = ("legacy_no_parent_work", "legacy_with_parent_predict", "repaired_with_parent_predict")


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _legacy_module():
    path = Path(__file__).with_name("legacy_fork_runtime.py")
    spec = importlib.util.spec_from_file_location("taxsyn_legacy_fork_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clients(seed: int) -> list[tuple[np.ndarray, np.ndarray, None]]:
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(2):
        matrix = rng.normal(size=(200, 20)).astype(np.float32)
        target = (matrix[:, 0] + matrix[:, 1] > 0).astype(np.float32)
        result.append((matrix, target, None))
    return result


def _params() -> dict:
    return {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 2, "nthread": 2}


def _predict(model: xgb.Booster, seed: int) -> None:
    matrix = np.random.default_rng(seed).normal(size=(100_000, 20)).astype(np.float32)
    model.set_param({"nthread": -1})
    model.predict(xgb.DMatrix(matrix))


def _trial(variant: str, trial: int, result_path: Path) -> int:
    result: dict = {"variant": variant, "trial": trial, "jobs": []}
    try:
        if xgb.build_info().get("USE_FEDERATED") is not True:
            raise RuntimeError("xgboost build_info()['USE_FEDERATED'] is not True")
        clients = _clients(1000 + trial)
        if variant.startswith("legacy"):
            train = _legacy_module().train_federated
            count = 2 if variant == "legacy_no_parent_work" else 3
            repaired = False
        else:
            from taxsyn_fl.federated_xgb import train_federated_job

            train, count, repaired = train_federated_job, 3, True
        for index in range(count):
            started = time.monotonic()
            try:
                value = train(
                    clients,
                    _params(),
                    3,
                    result_path.parent / f"{variant}_{trial}_{index}.json",
                    tls=None,
                    timeout=60,
                    **({"log_dir": result_path.parent / "logs"} if repaired else {"retries": 0}),
                )
                model = value[0] if repaired else value
                outcome = "ok"
            except TimeoutError as exc:
                result["jobs"].append({"job_index": index, "outcome": "TimeoutError", "seconds": round(time.monotonic() - started, 3), "detail": str(exc)})
                break
            except Exception as exc:  # noqa: BLE001 - experiment records exception type
                result["jobs"].append({"job_index": index, "outcome": type(exc).__name__, "seconds": round(time.monotonic() - started, 3), "detail": str(exc)})
                break
            result["jobs"].append({"job_index": index, "outcome": outcome, "seconds": round(time.monotonic() - started, 3)})
            if variant != "legacy_no_parent_work" and index < count - 1:
                _predict(model, trial * 10 + index)
        result["status"] = "complete"
    except Exception as exc:  # setup/capability errors
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    _write(result_path, result)
    return 0


def _kill_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


def _run_outer(variant: str, trial: int, directory: Path, timeout: int) -> dict:
    result_path = directory / f"{variant}_{trial}.json"
    command = [sys.executable, str(Path(__file__)), "--_trial", variant, "--_trial-index", str(trial), "--_result", str(result_path)]
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs)
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        return {"variant": variant, "trial": trial, "status": "HANG/OUTER_TIMEOUT", "jobs": [], "outer_timeout_seconds": timeout}
    if result_path.is_file():
        value = json.loads(result_path.read_text(encoding="utf-8"))
        value["subprocess_exit_code"] = process.returncode
        return value
    return {"variant": variant, "trial": trial, "status": "error", "jobs": [], "subprocess_exit_code": process.returncode, "output_tail": output[-2000:]}


def _hung(trial: dict) -> bool:
    return trial.get("status") == "HANG/OUTER_TIMEOUT" or any(
        job.get("outcome") == "TimeoutError" for job in trial.get("jobs", [])
    )


def _interpret(trials: list[dict], count: int) -> str:
    hangs = {variant: sum(_hung(item) for item in trials if item["variant"] == variant) for variant in VARIANTS}
    a, b, c = (hangs[name] for name in VARIANTS)
    if b >= 2 and a == 0 and c == 0:
        return f"legacy hung only with parent work between jobs in {b}/{count} trials; hypothesis confirmed on this host"
    if a == b == c == 0:
        return "legacy did not hang in any trial: hypothesis NOT supported on this host"
    return f"observed hangs: legacy/no-parent={a}/{count}, legacy/parent={b}/{count}, repaired/parent={c}/{count}; confirmation criteria were not met"


def run(out: Path, trials: int, timeout: int) -> int:
    directory = out / "trials"
    directory.mkdir(parents=True, exist_ok=True)
    values = [_run_outer(variant, trial, directory, timeout) for variant in VARIANTS for trial in range(trials)]
    report = {
        "environment": {
            "multiprocessing_start_method": mp.get_start_method(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "xgboost_version": xgb.__version__,
        },
        "trials_per_variant": trials,
        "outer_timeout_seconds": timeout,
        "variants": values,
        "interpretation": _interpret(values, trials),
    }
    _write(out / "hang_check.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--_trial", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--_trial-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--_result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._trial:
        if args._result is None:
            parser.error("internal trial requires --_result")
        return _trial(args._trial, args._trial_index, args._result)
    if args.out is None or args.trials < 1 or args.timeout < 1:
        parser.error("--out and positive --trials/--timeout are required")
    return run(args.out, args.trials, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
