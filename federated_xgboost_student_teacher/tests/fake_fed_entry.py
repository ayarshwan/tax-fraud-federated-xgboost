"""Stand-in for ``taxsyn_fl.fed_worker`` used to test the job runtime without XGBoost federated.

``python -m fake_fed_entry spec.json`` -- the server listens on ``port`` until ``world`` workers
have connected and disconnected; workers connect, then behave per ``spec["behavior"]``.
"""
import json
import socket
import subprocess
import sys
import time


def server(spec):
    if spec.get("behavior") == "dead":
        raise SystemExit(1)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", spec["port"]))
    srv.listen(spec["world"])
    done = 0
    srv.settimeout(0.5)
    # readiness probes from the runtime also connect; count only real workers (they send b"w")
    while done < spec["world"]:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue
        conn.settimeout(5)
        try:
            data = conn.recv(1)
        except OSError:
            data = b""
        if data == b"w":
            try:
                conn.recv(1)  # blocks until worker closes
            except OSError:
                pass
            done += 1
        conn.close()
    if spec.get("behavior") == "linger":
        time.sleep(3600)


def worker(spec):
    behavior = spec.get("behavior", "ok")
    if behavior == "crash":
        raise SystemExit(3)
    c = socket.create_connection(("127.0.0.1", spec["port"]), timeout=5)
    c.sendall(b"w")
    if behavior == "hang":
        if spec.get("grandchild_pid_file"):
            gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
            open(spec["grandchild_pid_file"], "w").write(str(gc.pid))
        time.sleep(3600)
    time.sleep(spec.get("work_seconds", 0.1))
    c.close()


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    {"server": server, "worker": worker}[spec["role"]](spec)
