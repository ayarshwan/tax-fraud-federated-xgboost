"""Process lifecycle for one federated-XGBoost job (one tracker + N workers).

Why this module exists
----------------------
CF-FSD makes K+1 federated trainings back-to-back in one parent process (K teacher folds and
the student).  The original implementation started the tracker and workers with
``multiprocessing.Process`` using the platform default start method.  On Linux that is
``fork``.  After the first job the parent has run ``Booster.predict`` (OpenMP) and so holds an
initialised OpenMP/gRPC runtime; a ``fork()`` child inheriting that state can deadlock with zero
CPU time -- exactly the "second call hangs, workers alive at 0% CPU" failure recorded in
``results/verified_2026-08-23/cf_fsd_state5_attempt_failed.log``.  (Not yet reproduced on a
federated-capable Linux build in this repository; see README "Sequential-job lifecycle".)

The runner below removes that whole class of failure instead of retrying around it:

* every role runs in a **fresh interpreter** (``python -m <entry> <spec.json>``), never a fork
  of the parent and never a re-import of the caller's ``__main__`` (so no ``if __name__ ==
  "__main__"`` requirement on callers);
* each role gets its own process group / session so the **whole tree** can be killed;
* readiness of the tracker port is **checked**, not slept for;
* a job is not finished until every process it started is dead -- verified, and recorded.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ENTRY = "taxsyn_fl.fed_worker"
_SRC_ROOT = str(Path(__file__).resolve().parents[1])  # directory that contains ``taxsyn_fl``


class FederatedJobError(RuntimeError):
    """A tracker/worker process failed (non-timeout)."""


class FederatedJobTimeout(TimeoutError):
    """The job did not finish inside its deadline; every process has been killed."""


def free_port() -> int:
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


@dataclass
class ProcRecord:
    role: str
    pid: int
    exit_code: int | None = None
    log: str = ""
    killed: bool = False


@dataclass
class JobInfo:
    job_id: str
    port: int
    world: int
    started_utc: str
    seconds_total: float = 0.0
    seconds_ready: float = 0.0
    procs: list[ProcRecord] = field(default_factory=list)
    orphans_after_cleanup: int = 0
    status: str = "running"

    def to_json(self) -> dict:
        return {
            "job_id": self.job_id,
            "port": self.port,
            "world": self.world,
            "started_utc": self.started_utc,
            "seconds_total": round(self.seconds_total, 3),
            "seconds_ready": round(self.seconds_ready, 3),
            "status": self.status,
            "orphans_after_cleanup": self.orphans_after_cleanup,
            "processes": [vars(p) for p in self.procs],
        }


def _popen(entry: str, spec_path: Path, log_path: Path, extra_pythonpath: list[str]) -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [_SRC_ROOT, *extra_pythonpath, *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    env["PYTHONUNBUFFERED"] = "1"
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    log = open(log_path, "wb")  # noqa: SIM115 - closed by the caller's cleanup via proc handle
    try:
        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, "-u", "-m", entry, str(spec_path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            close_fds=True,
            **kwargs,
        )
    finally:
        log.close()  # the child owns its inherited handle
    return proc


def _kill_tree(proc: subprocess.Popen, grace: float = 3.0) -> bool:
    """Terminate ``proc`` and its descendants. Returns True if a kill was needed."""
    if proc.poll() is not None:
        return False
    if os.name == "nt":
        subprocess.run(  # noqa: S603
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - unkillable process
        pass
    return True


def _tail(path: str | Path, n: int = 25) -> str:
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return "<log unavailable>"


def _port_open(port: int) -> bool:
    s = socket.socket()
    s.settimeout(0.25)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def run_federated_job(
    *,
    server_spec: dict,
    worker_specs: list[dict],
    timeout: float = 300.0,
    ready_timeout: float = 30.0,
    server_exit_grace: float = 3.0,
    log_dir: str | Path | None = None,
    entry: str = DEFAULT_ENTRY,
    extra_pythonpath: list[str] | None = None,
) -> JobInfo:
    """Run one tracker and ``len(worker_specs)`` workers to completion, then reap everything.

    ``server_spec`` / ``worker_specs`` are JSON-serialisable dicts handed to ``entry``'s ``main``.
    A blocking tracker that does not exit within ``server_exit_grace`` is terminated and recorded
    with ``killed=True``; this is normal cleanup and is not treated as an error.
    Raises ``FederatedJobTimeout`` / ``FederatedJobError`` after killing every process.
    """
    extra = list(extra_pythonpath or [])
    job_id = uuid.uuid4().hex[:12]
    t0 = time.monotonic()
    info = JobInfo(
        job_id=job_id,
        port=int(server_spec["port"]),
        world=len(worker_specs),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    own_tmp = tempfile.TemporaryDirectory(prefix=f"taxsyn_fedjob_{job_id}_")
    logs = Path(log_dir) / job_id if log_dir else Path(own_tmp.name)
    logs.mkdir(parents=True, exist_ok=True)
    popens: list[tuple[ProcRecord, subprocess.Popen]] = []
    failure: Exception | None = None
    try:
        spec_dir = Path(own_tmp.name)

        def start(role: str, spec: dict) -> subprocess.Popen:
            sp = spec_dir / f"{role}.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            lp = logs / f"{role}.log"
            p = _popen(entry, sp, lp, extra)
            rec = ProcRecord(role=role, pid=p.pid, log=str(lp))
            info.procs.append(rec)
            popens.append((rec, p))
            return p

        server = start("server", server_spec)
        ready_deadline = time.monotonic() + ready_timeout
        while not _port_open(info.port):
            if server.poll() is not None:
                raise FederatedJobError(
                    f"tracker exited ({server.returncode}) before listening on {info.port}:\n"
                    + _tail(logs / "server.log")
                )
            if time.monotonic() > ready_deadline:
                raise FederatedJobTimeout(f"tracker not listening on {info.port} after {ready_timeout}s")
            time.sleep(0.05)
        info.seconds_ready = time.monotonic() - t0

        workers = [start(f"worker{i}", s) for i, s in enumerate(worker_specs)]
        deadline = time.monotonic() + timeout
        while True:
            codes = [w.poll() for w in workers]
            bad = [i for i, c in enumerate(codes) if c not in (None, 0)]
            if bad:
                i = bad[0]
                raise FederatedJobError(
                    f"worker{i} exited {codes[i]}:\n" + _tail(logs / f"worker{i}.log")
                )
            if server.poll() not in (None, 0):
                raise FederatedJobError(
                    f"tracker exited {server.returncode}:\n" + _tail(logs / "server.log")
                )
            if all(c == 0 for c in codes):
                break
            if time.monotonic() > deadline:
                alive = [i for i, c in enumerate(codes) if c is None]
                raise FederatedJobTimeout(
                    f"workers {alive} still running after {timeout}s (tracker log tail:\n"
                    + _tail(logs / "server.log") + ")"
                )
            time.sleep(0.05)
        # Give the tracker a moment to return on its own before normal cleanup terminates it.
        try:
            server.wait(timeout=server_exit_grace)
        except subprocess.TimeoutExpired:
            pass  # reaped (and recorded as killed) in ``finally``
    except Exception as exc:  # noqa: BLE001 - re-raised after cleanup
        failure = exc
    finally:
        for rec, p in popens:
            rec.killed = _kill_tree(p)
            rec.exit_code = p.returncode
        info.orphans_after_cleanup = sum(1 for _, p in popens if p.poll() is None)
        info.seconds_total = time.monotonic() - t0
        info.status = "failed" if failure else "ok"
        (logs / "job.json").write_text(json.dumps(info.to_json(), indent=2), encoding="utf-8")
        own_tmp.cleanup()
    if failure is not None:
        raise failure
    if info.orphans_after_cleanup:
        raise FederatedJobError(f"{info.orphans_after_cleanup} process(es) survived cleanup")
    return info
