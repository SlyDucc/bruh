"""One world viewer at a time, started by the dashboard on a run's snapshot.

The viewer (`python -m evolutionary_neural_networks.viewer`) loads the snapshot and simulates on from it,
on its own port; the dashboard page shows it in a frame. A snapshot holds the whole world state, random key
included, so on the same code and machine the viewer replays what the run did after that step. Starting
a new snapshot stops the old viewer, as each one holds GPU memory. The viewer stops with the dashboard.

For an evolution search run, the "snapshot" is a genome file (.npz): the viewer then shows one benchmark arena
episode of those genomes (`--arena`, bench/replay.py), with the genome rank and the benchmark seed given.
"""

from __future__ import annotations

import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

VIEWER_MEM_FRACTION = 0.15
MAX_SEED = 2**32 - 1  # the viewer's highest seed (viewer/sim.py; not imported, as that module needs JAX)


class ViewerProcess:
    def __init__(self, project: pathlib.Path, runs_root: pathlib.Path, port: int, python: str = sys.executable):
        self.project = project
        self.runs_root = runs_root
        self.port = port
        self.python = python
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._snapshot: str | None = None
        self._arena: dict | None = None  # {"rank", "seed"} when the viewer shows a genome file
        self._log = runs_root.parent / "runs" / ".viewer.log"

    def _check_snapshot(self, snapshot) -> pathlib.Path:
        if not isinstance(snapshot, str) or not snapshot.endswith((".pkl", ".npz")):
            raise ValueError("snapshot must be a .pkl or genome .npz path from a run")
        path = (self.project / snapshot).resolve()
        if not path.is_relative_to(self.runs_root.resolve()) or not path.is_file():
            raise ValueError(f"no snapshot {snapshot!r} in runs/")
        return path

    @staticmethod
    def _check_int(name: str, value, default: int, high: int) -> int:
        if value is None:
            return default
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= high:
            raise ValueError(f"{name} must be a whole number from 0 to {high}")
        return value

    def _ready(self) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                return True
        except OSError:
            return False

    def status(self) -> dict:
        with self._lock:
            proc, snapshot, arena = self._proc, self._snapshot, self._arena
        alive = proc is not None and proc.poll() is None
        out = {"port": self.port, "snapshot": snapshot, "alive": alive, "ready": alive and self._ready()}
        if arena is not None:
            out["arena"] = dict(arena)
        if proc is not None and not alive:
            out["exit_code"] = proc.returncode
            out["log"] = self.log_tail()
        return out

    def log_tail(self, lines: int = 30) -> str:
        try:
            return "\n".join(self._log.read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return ""

    def start(self, snapshot, rank=None, seed=None) -> dict:
        """Shows a snapshot (.pkl), or an arena episode of genome `rank` on benchmark `seed` of a genome file."""
        path = self._check_snapshot(snapshot)
        rel = str(path.relative_to(self.project))
        arena = None
        if path.suffix == ".npz":
            arena = {
                "rank": self._check_int("rank", rank, 0, 2**31 - 1),
                "seed": self._check_int("seed", seed, 0, MAX_SEED),
            }
        self.stop()
        if self._ready():
            raise ValueError(f"port {self.port} is in use by another program; start the dashboard with --viewer-port")
        argv = [self.python, "-m", "evolutionary_neural_networks.viewer"]
        if arena is None:
            argv += ["--load", rel]
        else:
            argv += ["--arena", rel, "--arena-rank", str(arena["rank"]), "--arena-seed", str(arena["seed"])]
        argv += ["--port", str(self.port), "--no-log", "--start-paused"]
        env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION=str(VIEWER_MEM_FRACTION))
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log, "wb") as log:
            proc = subprocess.Popen(
                argv,
                cwd=self.project,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        with self._lock:
            self._proc, self._snapshot, self._arena = proc, rel, arena
        return self.status()

    def stop(self) -> None:
        with self._lock:
            proc, self._proc, self._snapshot, self._arena = self._proc, None, None, None
        if proc is None or proc.poll() is not None:
            return
        proc.send_signal(signal.SIGINT)  # the viewer stops its server and simulation on Ctrl+C
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        deadline = time.time() + 2
        while self._ready() and time.time() < deadline:  # let the port close before a new viewer binds it
            time.sleep(0.05)
