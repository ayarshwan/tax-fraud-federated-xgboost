"""Lifecycle tests for the federated job runner (no federated-enabled xgboost needed)."""
from pathlib import Path

import numpy as np
import psutil
import pytest

from taxsyn_fl.fed_runtime import (
    FederatedJobError,
    FederatedJobTimeout,
    free_port,
    run_federated_job,
)

TESTS_DIR = str(Path(__file__).parent)
ENTRY = "fake_fed_entry"


def _job(
    world=3,
    behaviors=None,
    timeout=20,
    server_behavior=None,
    server_exit_grace=10,
    log_dir=None,
    **kw,
):
    port = free_port()
    behaviors = behaviors or ["ok"] * world
    server = {"role": "server", "world": world, "port": port, "behavior": server_behavior}
    workers = [
        {"role": "worker", "rank": i, "world": world, "port": port, "behavior": b, **kw}
        for i, b in enumerate(behaviors)
    ]
    return run_federated_job(
        server_spec=server,
        worker_specs=workers,
        timeout=timeout,
        ready_timeout=15,
        server_exit_grace=server_exit_grace,
        log_dir=log_dir,
        entry=ENTRY,
        extra_pythonpath=[TESTS_DIR],
    )


def _alive(pids):
    return [p for p in pids if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE]


def test_sequential_jobs_all_finish_and_leave_no_processes():
    """The CF-FSD shape: K teachers + student = K+1 back-to-back jobs in one parent process."""
    pids = []
    for _ in range(6):
        # the parent does real numeric work between jobs, as run_cf_fsd does with Booster.predict
        a = np.random.default_rng(0).normal(size=(400, 400))
        _ = a @ a
        info = _job(world=5)
        assert info.status == "ok"
        assert info.orphans_after_cleanup == 0
        assert [p.exit_code for p in info.procs if p.role.startswith("worker")] == [0] * 5
        pids += [p.pid for p in info.procs]
    assert _alive(pids) == []


def test_hung_worker_times_out_and_whole_tree_is_killed(tmp_path):
    pidfile = tmp_path / "grandchild.pid"
    with pytest.raises(FederatedJobTimeout):
        _job(world=2, behaviors=["ok", "hang"], timeout=3, grandchild_pid_file=str(pidfile))
    gc = int(pidfile.read_text())
    assert _alive([gc]) == []  # grandchild of the hung worker is dead too


def test_worker_crash_fails_fast_with_log_tail():
    with pytest.raises(FederatedJobError, match="worker1 exited 3"):
        _job(world=2, behaviors=["ok", "crash"], timeout=30)


def test_tracker_that_dies_before_listening_is_reported():
    with pytest.raises(FederatedJobError, match="tracker exited"):
        _job(world=2, server_behavior="dead")


def test_lingering_tracker_is_normal_cleanup_and_no_process_survives(tmp_path):
    info = _job(
        world=2, server_behavior="linger", server_exit_grace=0.1, log_dir=tmp_path
    )

    tracker = next(proc for proc in info.procs if proc.role == "server")
    workers = [proc for proc in info.procs if proc.role.startswith("worker")]
    assert info.status == "ok"
    assert tracker.killed is True
    assert [proc.exit_code for proc in workers] == [0, 0]
    assert all(proc.killed is False for proc in workers)
    assert info.orphans_after_cleanup == 0
    assert _alive([proc.pid for proc in info.procs]) == []


def test_failed_job_does_not_poison_the_next_one():
    with pytest.raises(FederatedJobError):
        _job(world=2, behaviors=["crash", "ok"])
    assert _job(world=2).status == "ok"
