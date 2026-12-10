"""Arena replay jobs (ADR 0008 section 5): one recording at a time, in a child process.

The dashboard server stays on the standard library and never imports JAX. A replay job runs
`python -m evolutionary_neural_networks.bench.replay` (which imports JAX) as a child process with
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.3`. Only one job runs at a time, because each job uses GPU memory,
and a job refuses to start when the GPU has too little free memory (a training run may be using it).

Replay files live in `runs/<run>/replays/<genome stem>-r<rank>-s<seed>.npz`. The `.npz` reader below is
a small standard-library reader for the recorded arrays, so the JSON data route needs no JAX and no NumPy.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import time
import zipfile
import zlib
from array import array

from evolutionary_neural_networks.dashboard.files import check_name
from evolutionary_neural_networks.dashboard.gpu import gpu_status

MEM_FRACTION = "0.3"
MIN_FREE_FRACTION = 0.30  # the child's XLA share of the whole GPU; refuse when free memory is below it
MIN_FREE_MB = 1024
MAX_SEED = 2**31 - 1
MAX_DATA_ELEMENTS = 2_000_000  # the /data route omits brain activity above this many numbers
REPLAY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.npz$")
_DTYPES = {"<f4": "f", "<f8": "d", "<i8": "q", "<i4": "i", "<i2": "h", "<u4": "I", "<u2": "H", "|u1": "B", "|b1": "B"}


@dataclasses.dataclass(frozen=True)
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


def _check_int(name: str, value, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}")
    return value


def _npy_header(data: bytes) -> tuple[str, tuple, bool, int]:
    """(dtype, shape, fortran order, data offset) of one .npy entry."""
    if len(data) < 10 or not data.startswith(b"\x93NUMPY"):
        raise ValueError("not a .npy array")
    major = data[6]
    if major == 1:
        hlen = struct.unpack_from("<H", data, 8)[0]
        offset = 10 + hlen
        header = data[10:offset]
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", data, 8)[0]
        offset = 12 + hlen
        header = data[12:offset]
    else:
        raise ValueError(f"unsupported .npy version {major}")
    if offset > len(data):
        raise ValueError("truncated .npy header in replay file")
    try:
        meta = ast.literal_eval(header.decode("latin1").strip())
        return str(meta["descr"]), tuple(int(d) for d in meta["shape"]), bool(meta["fortran_order"]), offset
    except (KeyError, IndexError, TypeError, ValueError, SyntaxError) as e:
        raise ValueError(f"unreadable .npy header in replay file: {e}") from e


def _read_array(data: bytes) -> tuple[str, tuple, list]:
    """One .npy entry as (dtype, shape, flat values). Supports the numeric dtypes the recorder writes."""
    descr, shape, fortran, offset = _npy_header(data)
    raw = data[offset:]
    count = 1
    for d in shape:
        count *= d
    if descr.startswith("<U"):
        width = int(descr[2:])
        if len(raw) < count * width * 4:
            raise ValueError("truncated array in replay file")
        text = raw[: count * width * 4].decode("utf-32-le").rstrip("\x00")
        return descr, shape, [text]
    code = _DTYPES.get(descr)
    if code is None:
        raise ValueError(f"unsupported array dtype {descr!r} in replay file")
    values = array(code)
    if len(raw) < count * values.itemsize:
        raise ValueError("truncated array in replay file")
    values.frombytes(raw[: count * values.itemsize])
    if struct.pack("@i", 1) != struct.pack("<i", 1) and descr.startswith("<"):
        values.byteswap()
    if fortran:
        raise ValueError("fortran-order arrays are not supported in replay files")
    return descr, shape, list(values)


def read_npz(path: pathlib.Path) -> dict[str, tuple[str, tuple, list]]:
    """Reads a recorded replay .npz (a zip of .npy arrays) with the standard library only."""
    try:
        with zipfile.ZipFile(path) as zf:
            return {n.removesuffix(".npy"): _read_array(zf.read(n)) for n in zf.namelist() if n.endswith(".npy")}
    except ValueError:
        raise
    except (OSError, EOFError, RuntimeError, struct.error, zlib.error, zipfile.BadZipFile) as e:
        raise ValueError(f"cannot read replay file {path.name}: {e}") from e


def _nested(shape: tuple, flat: list, is_float: bool):
    """Reshapes flat values to nested lists (row-major), rounding floats to 4 decimal places."""
    if len(flat) < _count(shape):
        raise ValueError("truncated array in replay file")
    it = iter(flat)

    def build(dims):
        if not dims:
            try:
                v = next(it)
            except StopIteration as e:
                raise ValueError("truncated array in replay file") from e
            return round(float(v), 4) if is_float else v
        return [build(dims[1:]) for _ in range(dims[0])]

    return build(shape)


def _count(shape: tuple) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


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
        run_args: dict = {}
        try:
            cfg = json.loads((run_dir / "config.json").read_text())
            if isinstance(cfg, dict) and isinstance(cfg.get("args"), dict):
                run_args = cfg["args"]
        except (OSError, ValueError):
            run_args = {}
        if benchmark is None and isinstance(run_args.get("benchmark"), str) and run_args["benchmark"]:
            benchmark = run_args["benchmark"].split(",")[0].strip()
        if group_mode is None and isinstance(run_args.get("group_mode"), str) and run_args["group_mode"]:
            group_mode = run_args["group_mode"]
        if steps is None and isinstance(run_args.get("steps"), int) and not isinstance(run_args.get("steps"), bool):
            steps = run_args["steps"]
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
        env = dict(os.environ, XLA_PYTHON_CLIENT_MEM_FRACTION=MEM_FRACTION)
        src = str(self.project / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log_path = out_dir / (name + ".log")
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
        arrays = read_npz(path)
        try:
            info = json.loads(str(arrays["info"][2][0]))
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"replay file {name} has no readable metadata") from e

        def nested(key):
            descr, shape, flat = arrays[key]
            return _nested(shape, flat, descr.startswith("<f"))

        for key in (
            "positions",
            "energy",
            "alive",
            "last_action",
            "sent_msgs",
            "heard_msgs",
            "food_per_cell",
            "predator_positions",
        ):
            if key not in arrays:
                raise ValueError(f"replay file {name} is missing the {key} array")
        try:
            sent_shape = arrays["sent_msgs"][1]
            steps = int(info["steps"])
            agents = int(info["agents"])
            map_size = [int(info["map"][0]), int(info["map"][1])]
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ValueError(f"replay file {name} has unreadable metadata") from e
        try:
            out_arrays = {
                "positions": nested("positions"),
                "energy": nested("energy"),
                "alive": [[bool(v) for v in row] for row in nested("alive")],
                "actions": nested("last_action"),
                "sent": nested("sent_msgs"),
                "heard": nested("heard_msgs"),
                "food": nested("food_per_cell"),
                "predators": nested("predator_positions"),
            }
        except KeyError as e:
            raise ValueError(f"replay file {name} is missing an array") from e
        if "food_eaten" in arrays:
            out_arrays["food_eaten"] = nested("food_eaten")
        if "age" in arrays:
            out_arrays["age"] = nested("age")
        act_key = (
            "node_activity" if "node_activity" in arrays else "brain_activity" if "brain_activity" in arrays else None
        )
        activity_included = act_key is not None and _count(arrays[act_key][1]) <= MAX_DATA_ELEMENTS
        if activity_included:
            out_arrays["activity"] = nested(act_key)

        def opt_int(key):
            v = info.get(key)
            return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

        def opt_float(key):
            v = info.get(key)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        raw_agents = info.get("activity_agents")
        activity_agents = [int(a) for a in raw_agents] if isinstance(raw_agents, list) else []
        brain = info.get("brain_graph")
        if "node_activity" not in arrays or not (isinstance(brain, dict) and isinstance(brain.get("nodes"), list)):
            brain = None
        return {
            "meta": {
                "steps": steps,
                "agents": agents,
                "map": map_size,
                "channels": int(sent_shape[-1]) if len(sent_shape) == 3 else 0,
                "hear_range": opt_float("hear_range"),
                "vision_range": opt_int("vision_range"),
                "scout_vision_range": opt_int("scout_vision_range"),
                "scout_agent": opt_int("scout_agent"),
                "selected_agent": opt_int("selected_agent") or 0,
                "activity_agents": activity_agents,
                "activity_included": activity_included,
                "brain": brain,
            },
            "arrays": out_arrays,
        }
