"""Manages dashboard arena replay recording jobs."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading
import time

from evolutionary_neural_networks.dashboard.files import check_name
from evolutionary_neural_networks.dashboard.gpu import gpu_status
from evolutionary_neural_networks.dashboard.replay_io import REPLAY_NAME, _check_int, read_npz, replay_data_from_arrays

MIN_FREE_MB = 1024

MEM_FRACTION = "0.3"

MIN_FREE_FRACTION = 0.30

MAX_SEED = 2**31 - 1


class RawBody:
    """A handler result the server sends as-is (the .npz download), not as JSON."""

    body: bytes
    content_type: str = "application/octet-stream"
    filename: str | None = None


_QUERY_GPU = object()


def check_gpu_free(status=_QUERY_GPU) -> dict | None:
    """Raises ValueError with the reason when there is no safe free GPU memory for a replay child.

    `status` is a gpu_status()-shaped dict, None for no GPU (fine: the child then runs on CPU), or the
    default, which queries nvidia-smi. The free memory must cover both 1 GiB and the child's 30% share.
    """
    st = gpu_status() if status is _QUERY_GPU else status
    if st is None:
        return None
    total, used = int(st["memory_total_mb"]), int(st["memory_used_mb"])
    free = total - used
    need = max(MIN_FREE_MB, int(MIN_FREE_FRACTION * total))
    if free < need:
        raise ValueError(
            f"not enough free GPU memory for a replay job: {free} MiB free of {total} MiB "
            f"({used} MiB used, probably by a training run); stop it or wait for it to finish"
        )
    return st


class ReplayJobs:
    """Starts, tracks, and serves arena replay recordings for runs. One job at a time."""

    def __init__(self, project: pathlib.Path, runs_root: pathlib.Path, python: str = sys.executable, gpu_check=None):
        self.project = pathlib.Path(project)
        self.runs_root = pathlib.Path(runs_root)
        self.python = python
        self._gpu_check = gpu_check or check_gpu_free
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._seq = 0

    def _run_dir(self, run: str) -> pathlib.Path:
        path = self.runs_root / check_name(run)
        if not path.is_dir():
            raise KeyError(run)
        return path

    def _genome_path(self, run_dir: pathlib.Path, genome) -> pathlib.Path:
        if not isinstance(genome, str) or not genome:
            raise ValueError("genome must be a genome file name in the run (for example genomes-best.npz)")
        if "/" in genome:  # a project-relative path such as runs/<run>/genomes-best.npz
            path = (self.project / genome).resolve()
            if not path.is_relative_to(run_dir.resolve()) or path.suffix != ".npz" or not path.is_file():
                raise ValueError(f"no genome file {genome!r} in this run")
            return path
        if not REPLAY_NAME.match(genome) or ".." in genome:
            raise ValueError("genome must be a .npz file name in the run (for example genomes-best.npz)")
        path = run_dir / genome
        if not path.is_file():
            raise ValueError(f"no genome file {genome!r} in this run")
        return path

    @staticmethod
    def replay_name(genome_path: pathlib.Path, rank: int, seed: int) -> str:
        return f"{genome_path.name.removesuffix('.npz')}-r{rank}-s{seed}.npz"

    @staticmethod
    def _run_job_defaults(run_dir: pathlib.Path) -> dict:
        """The run's config.json args (its benchmark, group mode, steps) for job defaults."""
        try:
            cfg = json.loads((run_dir / "config.json").read_text())
            if isinstance(cfg, dict) and isinstance(cfg.get("args"), dict):
                return cfg["args"]
        except (OSError, ValueError):
            pass
        return {}

    @staticmethod
    def _job_defaults(run_args: dict, benchmark, group_mode, steps):
        """Caller choices win; missing ones fall back to the run's own config args."""
        if benchmark is None and isinstance(run_args.get("benchmark"), str) and run_args["benchmark"]:
            benchmark = run_args["benchmark"].split(",")[0].strip()
        if group_mode is None and isinstance(run_args.get("group_mode"), str) and run_args["group_mode"]:
            group_mode = run_args["group_mode"]
        if steps is None and isinstance(run_args.get("steps"), int) and not isinstance(run_args.get("steps"), bool):
            steps = run_args["steps"]
        return benchmark, group_mode, steps

    def _replay_argv(self, genome_path, rank, seed, out_path, steps, benchmark, group_mode, activity):
        """The bench.replay child command for one recording job."""
        argv = [
            self.python,
            "-m",
            "evolutionary_neural_networks.bench.replay",
            "--genome",
            str(genome_path),
            "--rank",
            str(rank),
            "--seed",
            str(seed),
            "--out",
            str(out_path),
        ]
        if steps is not None:
            argv += ["--steps", str(steps)]
        if benchmark:
            argv += ["--benchmark", str(benchmark)]
        if group_mode:
            argv += ["--group-mode", str(group_mode)]
        if activity:
            argv += ["--activity", activity]
        return argv

    def _launch_job(self, job, argv, out_dir, out_path):
        """Starts the recording child; on failure marks the job failed and raises ValueError."""
        env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION=MEM_FRACTION)
        src = str(self.project / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log_path = out_dir / (out_path.name + ".log")
        try:
            with open(log_path, "wb") as log:
                proc = subprocess.Popen(
                    argv,
                    cwd=self.project,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as e:
            with self._lock:
                job.update(status="failed", error=f"{type(e).__name__}: {e}", finished=time.time())
            raise ValueError(f"cannot start the replay job: {e}") from e
        with self._lock:
            job.update(status="running", pid=proc.pid, started=time.time())
        threading.Thread(target=self._wait, args=(job, proc, out_path, log_path), daemon=True).start()
        return job

    def start(
        self, run: str, genome, rank=None, seed=None, *, steps=None, benchmark=None, group_mode=None, activity=None
    ) -> dict:
        """Starts one recording job (queued jobs are refused while another runs); returns the job dict."""
        run_dir = self._run_dir(run)
        genome_path = self._genome_path(run_dir, genome)
        rank = _check_int("rank", 0 if rank is None else rank, 0, 2**31 - 1)
        seed = _check_int("seed", 0 if seed is None else seed, 0, MAX_SEED)
        if steps is not None:
            steps = _check_int("steps", steps, 1, 100_000)
        if activity is not None and activity not in ("auto", "all", "selected"):
            raise ValueError("activity must be auto, all, or selected")
        name = self.replay_name(genome_path, rank, seed)
        # The run's own config.json args travel with the job: recording must rebuild the arena the search
        # scored in (its benchmark, group mode, steps, and growing settings), not the genome file's meta
        # defaults. Explicit caller choices above still win over the run args.
        benchmark, group_mode, steps = self._job_defaults(self._run_job_defaults(run_dir), benchmark, group_mode, steps)
        self._gpu_check()
        with self._lock:
            active = next((j for j in self._jobs.values() if j["status"] in ("queued", "running")), None)
            if active is not None:
                raise ValueError(f"a replay job is already {active['status']} ({active['id']}); wait for it first")
            self._seq += 1
            job = {
                "id": f"job-{self._seq:04d}",
                "run": run,
                "genome": genome_path.name,
                "rank": rank,
                "seed": seed,
                "name": name,
                "status": "queued",
                "error": None,
                "created": time.time(),
            }
            self._jobs[job["id"]] = job
        out_dir = run_dir / "replays"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / name
        argv = self._replay_argv(genome_path, rank, seed, out_path, steps, benchmark, group_mode, activity)
        self._launch_job(job, argv, out_dir, out_path)
        return dict(job)

    def _wait(self, job: dict, proc: subprocess.Popen, out_path: pathlib.Path, log_path: pathlib.Path) -> None:
        rc = proc.wait()
        if rc == 0 and out_path.is_file():
            with self._lock:
                job.update(status="done", finished=time.time())
        else:
            try:
                tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-20:])
            except OSError:
                tail = ""
            with self._lock:
                job.update(status="failed", finished=time.time(), error=tail or f"replay job exited with code {rc}")

    def list(self, run: str) -> dict:
        """The run's replay files and the jobs recorded for it, newest jobs last."""
        run_dir = self._run_dir(run)
        out_dir = run_dir / "replays"
        files = []
        if out_dir.is_dir():
            for p in sorted(out_dir.glob("*.npz")):
                try:
                    st = p.stat()
                except OSError:
                    continue
                files.append({"name": p.name, "size": st.st_size, "mtime": st.st_mtime})
        with self._lock:
            jobs = [dict(j) for j in self._jobs.values() if j["run"] == run]
        return {"files": files, "jobs": jobs}

    def file_path(self, run: str, name: str) -> pathlib.Path:
        """The path of replay file `name` of `run`; KeyError if there is no such file."""
        run_dir = self._run_dir(run)
        if not isinstance(name, str) or not REPLAY_NAME.match(name) or ".." in name or "/" in name or "\\" in name:
            raise ValueError(f"bad replay file name {name!r}")
        path = (run_dir / "replays" / name).resolve()
        if not path.is_relative_to((run_dir / "replays").resolve()) or not path.is_file():
            raise KeyError(name)
        return path

    def data(self, run: str, name: str) -> dict:
        """The replay as JSON for the web view: {meta, arrays}, floats rounded to 4 decimal places.

        Positions and predator positions are in cell units. `food` is [step][cell] with the cell index
        x * map_h + y (terrain [x][y], flattened). Brain `activity` is included only when present in the
        file and not huge (over MAX_DATA_ELEMENTS numbers); it is node-aligned [step][agent][node] when
        the file has `node_activity` (with `meta.brain`), else the flattened [step][stored agent][leaf].
        `activity_included` in meta is False when activity was omitted. A truncated or corrupt file
        raises ValueError. `food_eaten` is [step][agent] when present in the file, and `age` likewise.
        """
        path = self.file_path(run, name)
        if path.stat().st_size > 512 * 1024 * 1024:
            raise ValueError("replay file is too large to send as JSON")
        return replay_data_from_arrays(read_npz(path), name)
