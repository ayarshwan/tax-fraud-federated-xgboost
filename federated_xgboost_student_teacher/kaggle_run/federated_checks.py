#!/usr/bin/env python3
"""Real-transport smoke and sequential stress checks for federated XGBoost."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xgboost as xgb

# Support direct execution from a source checkout as well as an installed package.
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if SOURCE_ROOT.is_dir():
    sys.path.insert(0, str(SOURCE_ROOT))

from taxsyn_fl.federated_xgb import train_federated_job


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _federated_build() -> None:
    info = xgb.build_info()
    if info.get("USE_FEDERATED") is not True:
        raise RuntimeError("xgboost build_info()['USE_FEDERATED'] is not True: " + repr(info))


def _clients(seed: int, clients: int, rows: int, features: int) -> list[tuple[np.ndarray, np.ndarray, None]]:
    rng = np.random.default_rng(seed)
    shards = []
    for _ in range(clients):
        matrix = rng.normal(size=(rows, features)).astype(np.float32)
        target = (matrix[:, 0] + 0.4 * matrix[:, 1] + rng.normal(size=rows) > 0).astype(np.float32)
        shards.append((matrix, target, None))
    return shards


def _port_bindable(port: int) -> bool:
    sock = socket.socket()
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _pid_alive(pid: int) -> bool:
    import psutil

    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _worker_processes() -> list[dict]:
    import psutil

    found = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = process.info.get("cmdline") or []
            command = " ".join(cmdline)
            if "taxsyn_fl.fed_worker" in command:
                found.append({"pid": process.info["pid"]})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def _exit_checks(processes: list) -> tuple[dict, dict]:
    workers = [item for item in processes if item.role.startswith("worker")]
    tracker = next((item for item in processes if item.role == "server"), None)
    workers_exit_zero = all(item.exit_code == 0 and not item.killed for item in workers)
    tracker_terminated = bool(tracker and tracker.killed)
    tracker_exit = {
        "exit_code": tracker.exit_code if tracker else None,
        "terminated_by_runtime": tracker_terminated,
    }
    tracker_exit_acceptable = bool(
        tracker
        and (
            (tracker.exit_code == 0 and not tracker_terminated)
            or (tracker_terminated and tracker.exit_code in (-15, -9) and workers_exit_zero)
        )
    )
    return tracker_exit, {
        "workers_exit_zero": workers_exit_zero,
        "tracker_exit_acceptable": tracker_exit_acceptable,
    }


def _params() -> dict:
    return {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "max_depth": 3,
        "eta": 0.2,
        "nthread": 2,
        "seed": 20261020,
    }


def smoke(out: Path) -> int:
    report: dict = {"status": "FAIL"}
    target = out / "smoke.json"
    try:
        _federated_build()
        model_path = out / "model.json"
        _, info = train_federated_job(
            _clients(1, 2, 300, 4), _params(), 3, model_path, timeout=300, log_dir=out / "logs"
        )
        loaded = xgb.Booster(model_file=str(model_path))
        del loaded
        value = info.to_json()
        pids_alive = {str(item.pid): _pid_alive(item.pid) for item in info.procs}
        workers = _worker_processes()
        tracker_exit, exit_checks = _exit_checks(info.procs)
        checks = {
            "model_exists_and_loads": model_path.is_file(),
            "job_status_ok": info.status == "ok",
            **exit_checks,
            "orphans_zero": info.orphans_after_cleanup == 0,
            "recorded_pids_dead": not any(pids_alive.values()),
            "port_rebindable": _port_bindable(info.port),
            "no_fed_worker_processes": not workers,
        }
        report = {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "job": value,
            "tracker_exit": tracker_exit,
            "pids_alive": pids_alive,
            "fed_worker_processes": workers,
            "checks": checks,
        }
    except Exception as exc:  # noqa: BLE001 - persist diagnostic before failing
        report["error"] = f"{type(exc).__name__}: {exc}"
    _write(target, report)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat()


def _parent_openmp_predict(model: xgb.Booster, seed: int) -> None:
    """Run a large parent-side prediction between federated child lifecycles."""
    rng = np.random.default_rng(seed)
    # Eight signal columns plus padding retain the specified 100000 x 20 OpenMP workload.
    matrix = np.zeros((100_000, 20), dtype=np.float32)
    matrix[:, :8] = rng.normal(size=(100_000, 8)).astype(np.float32)
    model.set_param({"nthread": -1})
    model.predict(xgb.DMatrix(matrix))


def _new_job_record(log_root: Path, before: set[Path]) -> dict | None:
    candidates = [path for path in log_root.glob("*/job.json") if path not in before]
    if not candidates:
        return None
    return json.loads(max(candidates, key=lambda path: path.stat().st_mtime).read_text(encoding="utf-8"))


def stress(out: Path) -> int:
    target = out / "stress.json"
    report: dict = {"status": "FAIL", "jobs": []}
    try:
        _federated_build()
        # The first eight columns are the requested generated features; zero padding lets the
        # same model exercise an exact 100000 x 20 DMatrix in the parent between jobs.
        base = _clients(10, 3, 800, 8)
        clients = [
            (np.pad(matrix, ((0, 0), (0, 12))).astype(np.float32), target_y, weight)
            for matrix, target_y, weight in base
        ]
        for index in range(6):
            log_root = out / "logs"
            prior_job_files = set(log_root.glob("*/job.json"))
            start_epoch = time.time()
            started = time.monotonic()
            record: dict = {"job_index": index, "start_epoch": start_epoch, "start_iso": _iso(start_epoch)}
            try:
                model, info = train_federated_job(
                    clients, _params(), 8, out / f"model_{index}.json", timeout=600, log_dir=out / "logs"
                )
                end_epoch = time.time()
                pids_alive = {str(item.pid): _pid_alive(item.pid) for item in info.procs}
                workers = _worker_processes()
                tracker_exit, exit_checks = _exit_checks(info.procs)
                checks = {
                    "job_status_ok": info.status == "ok",
                    **exit_checks,
                    "orphans_zero": info.orphans_after_cleanup == 0,
                    "recorded_pids_dead": not any(pids_alive.values()),
                    "port_rebindable": _port_bindable(info.port),
                    "no_fed_worker_processes": not workers,
                }
                record.update(
                    {
                        "end_epoch": end_epoch,
                        "end_iso": _iso(end_epoch),
                        "seconds": round(time.monotonic() - started, 3),
                        "port": info.port,
                        "processes": [
                            {"role": item.role, "pid": item.pid, "exit_code": item.exit_code, "killed": item.killed}
                            for item in info.procs
                        ],
                        "job_status": info.status,
                        "tracker_exit": tracker_exit,
                        "orphans_after_cleanup": info.orphans_after_cleanup,
                        "pids_alive": pids_alive,
                        "port_rebindable": checks["port_rebindable"],
                        "fed_worker_processes": workers,
                        "checks": checks,
                    }
                )
                good = all(checks.values())
                if not good:
                    raise RuntimeError("post-job lifecycle checks failed")
                _parent_openmp_predict(model, 100 + index)
                record["status"] = "PASS"
            except Exception as exc:  # noqa: BLE001 - partial report is required
                recovered = _new_job_record(log_root, prior_job_files)
                if recovered:
                    processes = recovered.get("processes", [])
                    pids_alive = {
                        str(item["pid"]): _pid_alive(int(item["pid"])) for item in processes
                    }
                    port = int(recovered["port"])
                    tracker_record = next(
                        (item for item in processes if item.get("role") == "server"), None
                    )
                    tracker_exit = {
                        "exit_code": tracker_record.get("exit_code") if tracker_record else None,
                        "terminated_by_runtime": bool(
                            tracker_record and tracker_record.get("killed", False)
                        ),
                    }
                    record.update(
                        {
                            "port": port,
                            "processes": [
                                {
                                    "role": item.get("role"),
                                    "pid": item.get("pid"),
                                    "exit_code": item.get("exit_code"),
                                    "killed": item.get("killed", False),
                                }
                                for item in processes
                            ],
                            "job_status": recovered.get("status"),
                            "tracker_exit": tracker_exit,
                            "orphans_after_cleanup": recovered.get("orphans_after_cleanup"),
                            "pids_alive": pids_alive,
                            "port_rebindable": _port_bindable(port),
                            "fed_worker_processes": _worker_processes(),
                        }
                    )
                record.setdefault("end_epoch", time.time())
                record.setdefault("end_iso", _iso(record["end_epoch"]))
                record.setdefault("seconds", round(time.monotonic() - started, 3))
                record["status"] = "FAIL"
                record["error"] = f"{type(exc).__name__}: {exc}"
                report["jobs"].append(record)
                _write(target, report)
                print(json.dumps(report, indent=2))
                return 1
            report["jobs"].append(record)
            _write(target, report)
        report["status"] = "PASS"
    except Exception as exc:  # capability or setup failure
        report["error"] = f"{type(exc).__name__}: {exc}"
    _write(target, report)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "stress"):
        child = subparsers.add_parser(name)
        child.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return smoke(args.out) if args.command == "smoke" else stress(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
