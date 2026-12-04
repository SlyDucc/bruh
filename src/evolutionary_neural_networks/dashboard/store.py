"""Experiments (saved option sets in experiments/*.json) and runs (directories in runs/) for the dashboard.

An experiment is {"name", "description", "options"}; options are trainer options (see options.py).
A run directory holds the trainer's files plus:

- run.json: the experiment it came from, the options and command of each launch, the process id, the exit
  code (when this dashboard saw the process end), and the notes.
- train.log: the trainer's output.

The dashboard also lists the runs of the evolution search (`evolutionary_neural_networks.es`): directories with
log.jsonl (one row for each generation) and config.json. It only reads them; it cannot start or stop them.

Runs are separate processes in their own session, so they keep running when the dashboard stops.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time

from evolutionary_neural_networks.dashboard import options as opts

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
TAIL_BYTES = 256 * 1024


def check_name(name) -> str:
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError("names use letters, digits, '.', '_' and '-' (at most 80, not starting with a symbol)")
    return name


def _read_json(path: pathlib.Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_json(path: pathlib.Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def _jsonl(path: pathlib.Path, tail_bytes: int | None = None) -> list[dict]:
    """Rows of a JSON-lines file (only the last tail_bytes if given; a cut first line is skipped)."""
    try:
        with open(path, "rb") as f:
            if tail_bytes is not None:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(0, size - tail_bytes))
                if size > tail_bytes:
                    f.readline()
            data = f.read()
    except OSError:
        return []
    rows = []
    for line in data.decode(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a line the trainer is still writing
    return rows


class Experiments:
    def __init__(self, root: pathlib.Path):
        self.root = root

    def _path(self, name: str) -> pathlib.Path:
        return self.root / f"{check_name(name)}.json"

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        out = []
        for path in sorted(self.root.glob("*.json")):
            data = _read_json(path)
            if isinstance(data, dict) and data.get("name") == path.stem:
                out.append(data)
        return out

    def get(self, name: str) -> dict:
        data = _read_json(self._path(name))
        if not isinstance(data, dict):
            raise KeyError(name)
        return data

    def save(self, name: str, description: str, options: dict, project: pathlib.Path, old_name: str | None = None):
        """Saves an experiment; with old_name, saves it under a new name and removes the old file. Returns it.

        Refuses to replace a different experiment with the same name.
        """
        path = self._path(name)
        data = {"name": name, "description": str(description or ""), "options": opts.clean(options, project)}
        if old_name != name and path.exists():
            raise ValueError(f"an experiment named {name!r} already exists")
        self.root.mkdir(parents=True, exist_ok=True)
        _write_json(path, data)
        if old_name and old_name != name:
            self._path(old_name).unlink(missing_ok=True)
        return data

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)


def _rewind(rows: list[dict]) -> list[dict]:
    """Rows in step order. A run continued from an older snapshot logs some steps again; the newer rows win."""
    out: list[dict] = []
    for r in rows:
        while out and out[-1]["step"] >= r["step"]:
            out.pop()
        out.append(r)
    return out


def _snapshot_step(path: pathlib.Path) -> int:
    try:
        return int(path.stem.removeprefix("step"))
    except ValueError:
        return -1


_BOOT_TIME = None


def _process_start(pid: int) -> float | None:
    """Unix time when process pid started (Linux /proc), or None."""
    global _BOOT_TIME
    try:
        if _BOOT_TIME is None:
            line = next(x for x in pathlib.Path("/proc/stat").read_text().splitlines() if x.startswith("btime "))
            _BOOT_TIME = float(line.split()[1])
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])  # field 22: start time in clock ticks after boot
        return _BOOT_TIME + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def trainer_alive(pid, not_after: float | None) -> bool:
    """True if pid is a running trainer that started no later than `not_after` (Unix time).

    The time check rejects a reused pid: a new process with an old run's pid started after that run
    recorded the pid.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 or not_after is None:
        return False
    try:
        cmd = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    if b"evolutionary_neural_networks.train" not in cmd:
        return False
    started = _process_start(pid)
    return started is not None and started <= not_after + 1.0


def is_es_run(d: pathlib.Path) -> bool:
    """True if d holds an evolution search run (log.jsonl and config.json, no trainer metrics.jsonl)."""
    return (d / "log.jsonl").exists() and (d / "config.json").exists() and not (d / "metrics.jsonl").exists()


def es_live_outs() -> set[pathlib.Path]:
    """The run directories (resolved) that a running evolution search writes to (Linux /proc)."""
    out = set()
    for proc in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            cmd = [a.decode(errors="replace") for a in (proc / "cmdline").read_bytes().split(b"\0")]
            if "evolutionary_neural_networks.es" not in cmd:
                continue
            arg = next((cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--out"), None)
            arg = arg or next((a.removeprefix("--out=") for a in cmd if a.startswith("--out=")), None)
            if arg:
                out.add(((proc / "cwd").resolve() / arg).resolve())
        except OSError:
            continue
    return out


def _es_rows(d: pathlib.Path) -> list[dict]:
    """The generation rows of an evolution search, in order, with "step" = generations done.

    A continued search appends to log.jsonl; its "sec" restarts at 0, and the row of each launch gets "launch".
    """
    rows, sec, launch = [], None, 0
    for r in _jsonl(d / "log.jsonl"):
        if not isinstance(r.get("generation"), int):
            continue
        if sec is not None and r.get("sec", 0) < sec:
            launch += 1
        sec = r.get("sec", 0)
        rows.append({**r, "step": r["generation"] + 1, "launch": launch})
    return _rewind(rows)


class _MetricsTail:
    """Reads a growing metrics.jsonl incrementally: all event rows and the newest data row."""

    def __init__(self):
        self.offset = 0
        self.buf = b""
        self.events: list[dict] = []
        self.last_line = b""

    def update(self, path: pathlib.Path) -> None:
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size < self.offset:  # the file was replaced: start again
            self.__init__()
        if size == self.offset:
            return
        with open(path, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        self.offset += len(data)
        lines = (self.buf + data).split(b"\n")
        self.buf = lines.pop()  # a line the trainer is still writing
        for line in lines:
            if b'"event"' in line:
                try:
                    self.events.append(json.loads(line))
                except ValueError:
                    continue
            elif line.strip():
                self.last_line = line

    def last(self) -> dict | None:
        try:
            return json.loads(self.last_line) if self.last_line else None
        except ValueError:
            return None


class Runs:
    def __init__(self, root: pathlib.Path, project: pathlib.Path, python: str = sys.executable):
        self.root = root
        self.project = project
        self.python = python
        self._lock = threading.Lock()
        self._tails: dict[str, _MetricsTail] = {}
        self._es_cache: dict[str, tuple[tuple, list[dict]]] = {}

    # ----- paths and status -----

    def _dir(self, name: str) -> pathlib.Path:
        path = self.root / check_name(name)
        if not path.is_dir():
            raise KeyError(name)
        return path

    def _tail(self, d: pathlib.Path) -> _MetricsTail:
        with self._lock:
            tail = self._tails.setdefault(d.name, _MetricsTail())
            tail.update(d / "metrics.jsonl")
            return tail

    @staticmethod
    def _live_pid(run: dict, events: list[dict]) -> int | None:
        """The pid of the trainer that is writing this run, if one is running."""
        start = next((e for e in reversed(events) if e.get("event") == "start"), None)
        if start and start.get("pid") and trainer_alive(start["pid"], start.get("time")):
            return start["pid"]
        launches = run.get("launches") or []
        if run.get("pid") and launches and trainer_alive(run["pid"], launches[-1].get("time")):
            return run["pid"]  # launched, but no start row yet (the trainer is still loading)
        return None

    def _status(self, run: dict, events: list[dict]) -> str:
        if self._live_pid(run, events):
            return "running"
        if run.get("exit_code") not in (None, 0):
            return "failed"
        last = next((e for e in reversed(events) if e.get("event") in ("stop", "start")), None)
        if last is None:
            return "failed" if run.get("launches") else "unknown"
        if last["event"] == "start":
            # A viewer log: its start rows have no end step, and the viewer writes no stop row.
            return "viewer" if "end" not in last else "failed"  # started, then died without a stop row
        start = next((e for e in reversed(events) if e.get("event") == "start"), None)
        if start and start.get("end") is not None and last.get("step", -1) >= start["end"]:
            return "finished"
        # The trainer writes a stop row in `finally`, also after an error, so a short run that was not
        # interrupted crashed.
        return "stopped" if last.get("interrupted") else "failed"

    def _es_rows(self, d: pathlib.Path) -> list[dict]:
        """_es_rows(d), read again only when log.jsonl changes."""
        try:
            st = (d / "log.jsonl").stat()
        except OSError:
            return []
        key = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._es_cache.get(d.name)
        if hit and hit[0] == key:
            return hit[1]
        rows = _es_rows(d)
        with self._lock:
            self._es_cache[d.name] = (key, rows)
        return rows

    def _es_summary(self, d: pathlib.Path, live: set[pathlib.Path] | None) -> dict:
        run = _read_json(d / "run.json", {}) or {}
        config = _read_json(d / "config.json", {}) or {}
        args = config.get("args") or {}
        rows = self._es_rows(d)
        last = rows[-1] if rows else None
        # The newest launch ran generations first .. first + args["generations"] - 1.
        first = next((r["generation"] for r in rows if last and r["launch"] == last["launch"]), 0)
        end = first + args["generations"] if isinstance(args.get("generations"), int) else None
        step = last["step"] if last else 0
        live = es_live_outs() if live is None else live
        if d.resolve() in live:
            status = "running"
        elif end is not None and step >= end:
            status = "finished"
        else:
            status = "stopped"
        scored = next((r for r in reversed(rows) if "skill_top" in r), None)
        try:
            mtime = (d / "log.jsonl").stat().st_mtime
        except OSError:
            mtime = None
        return {
            "name": d.name,
            "kind": "es",
            "experiment": args.get("benchmark"),
            "status": status,
            "step": step,
            "end": end,
            "time": mtime,
            "created": (d / "config.json").stat().st_mtime,
            "brain_types": [args["brain"]] if args.get("brain") else [],
            "bench": None,
            "skill": scored.get("skill_top") if scored else None,
            "notes": run.get("notes", ""),
            "launches": 0,
            "from_dashboard": False,
        }

    def summary(self, name: str, live: set[pathlib.Path] | None = None) -> dict:
        """The run's state; `live` is es_live_outs(), when the caller has it."""
        d = self._dir(name)
        if is_es_run(d):
            return self._es_summary(d, live)
        run = _read_json(d / "run.json", {}) or {}
        tail = self._tail(d)
        events, last = tail.events, tail.last()
        start = next((e for e in reversed(events) if e.get("event") == "start"), None)
        bench = _jsonl(d / "bench.jsonl", TAIL_BYTES)
        config = _read_json(d / "config.json", {}) or {}
        return {
            "name": name,
            "experiment": run.get("experiment"),
            "status": self._status(run, events),
            "step": last["step"] if last else (start or {}).get("step"),
            "end": (start or {}).get("end"),
            "time": (last or {}).get("time"),
            "created": run.get("created") or config.get("time") or d.stat().st_mtime,
            "brain_types": config.get("brain_types") or [],
            "bench": bench[-1] if bench else None,
            "notes": run.get("notes", ""),
            "launches": len(run.get("launches") or []),
            "from_dashboard": bool(run),
            "kind": "train",
        }

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        out = []
        live = es_live_outs()
        for d in self.root.iterdir():
            if not (d.is_dir() and NAME.match(d.name)):
                continue
            if (d / "metrics.jsonl").exists() or (d / "run.json").exists() or is_es_run(d):
                try:
                    out.append(self.summary(d.name, live))
                except (KeyError, OSError):
                    continue
        return sorted(out, key=lambda r: r["created"] or 0, reverse=True)

    def _snapshots(self, d: pathlib.Path) -> list[pathlib.Path]:
        return sorted((d / "snapshots").glob("step*.pkl"), key=_snapshot_step) if (d / "snapshots").is_dir() else []

    def detail(self, name: str) -> dict:
        d = self._dir(name)
        return {
            **self.summary(name),
            "run": _read_json(d / "run.json", {}) or {},
            "config": _read_json(d / "config.json", {}) or {},
            "snapshots": [str(p.relative_to(self.project)) for p in self._snapshots(d)],
            "genome_files": [
                str((d / f).relative_to(self.project)) for f in ("genomes-best.npz", "genomes.npz") if (d / f).is_file()
            ],
        }

    def metrics(self, name: str, since: float = -1) -> list[dict]:
        d = self._dir(name)
        if is_es_run(d):
            return [r for r in self._es_rows(d) if r["step"] > since]
        rows = _rewind([r for r in _jsonl(self._dir(name) / "metrics.jsonl") if "event" not in r and "step" in r])
        return [r for r in rows if r["step"] > since]

    def bench(self, name: str) -> list[dict]:
        d = self._dir(name)
        if is_es_run(d):
            return [r for r in self._es_rows(d) if "skill_top" in r]  # the validation scores every bench_every
        return _rewind([r for r in _jsonl(self._dir(name) / "bench.jsonl") if "step" in r])

    def log(self, name: str, lines: int = 200) -> str:
        d = self._dir(name)
        try:
            with open(d / ("es.log" if is_es_run(d) else "train.log"), "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(0, size - 64 * 1024))
                text = f.read().decode(errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    # ----- changes -----

    def set_notes(self, name: str, notes: str) -> None:
        d = self._dir(name)
        with self._lock:
            run = _read_json(d / "run.json", {}) or {}
            run["notes"] = str(notes)[:20_000]
            _write_json(d / "run.json", run)

    def _launch(self, d: pathlib.Path, run: dict, options: dict, from_step: int | None = None) -> None:
        """Starts the trainer for `options` in run directory d and records it in run.json. Call with the lock."""
        argv = [self.python, "-m", "evolutionary_neural_networks.train", *opts.to_argv(options)]
        argv += ["--log-dir", str(d.relative_to(self.project))]
        env = dict(os.environ)
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(options.get("mem_fraction", opts.MEM_FRACTION["default"]))
        log = open(d / "train.log", "ab")  # noqa: SIM115 - handed to the child process
        try:
            proc = subprocess.Popen(
                argv,
                cwd=self.project,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # keeps running if the dashboard stops; Ctrl+C there does not reach it
            )
        finally:
            log.close()
        launch = {"time": time.time(), "options": options, "argv": argv[1:]}
        if from_step is not None:
            launch["from_step"] = from_step
        run.setdefault("launches", []).append(launch)
        run["pid"] = proc.pid
        run["exit_code"] = None
        _write_json(d / "run.json", run)
        threading.Thread(target=self._wait, args=(d, proc), daemon=True).start()

    def _wait(self, d: pathlib.Path, proc: subprocess.Popen) -> None:
        code = proc.wait()
        with self._lock:
            run = _read_json(d / "run.json", {}) or {}
            if run.get("pid") == proc.pid:
                run["exit_code"] = code
                _write_json(d / "run.json", run)

    def start(self, experiment: str | None, options: dict, run_name: str | None = None) -> str:
        """Launches a new run of the trainer; returns the run name."""
        options = opts.clean(options, self.project)
        base = check_name(run_name) if run_name else check_name(experiment or "run")
        name = f"{base}-{time.strftime('%Y%m%d-%H%M%S')}"
        with self._lock:
            d = self.root / name
            if d.exists():
                raise ValueError(f"run {name} already exists; wait a second and try again")
            d.mkdir(parents=True)
            run = {"experiment": experiment, "created": time.time(), "notes": ""}
            self._launch(d, run, options)
        return name

    def resume(self, name: str, steps: int) -> None:
        """Continues a run that is not running from its newest snapshot, in the same directory."""
        d = self._dir(name)
        if is_es_run(d):
            raise ValueError("the dashboard cannot continue an evolution search run")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a whole number of at least 1")
        events = self._tail(d).events
        with self._lock:
            run = _read_json(d / "run.json", {}) or {}
            if self._live_pid(run, events):
                raise ValueError("the run is still running")
            snaps = self._snapshots(d)
            if not snaps:
                raise ValueError("the run has no snapshot to continue from")
            launches = run.get("launches") or []
            last = launches[-1].get("options", {}) if launches else {}
            options = {k: v for k, v in last.items() if k not in ("load", "steps")}
            options["load"], options["steps"] = str(snaps[-1].relative_to(self.project)), steps
            options = opts.clean(options, self.project)
            self._launch(d, run, options, from_step=_snapshot_step(snaps[-1]))

    def stop(self, name: str) -> None:
        """Asks the run to stop (SIGTERM): the trainer saves a snapshot of its last step and exits."""
        d = self._dir(name)
        if is_es_run(d):
            raise ValueError("the dashboard cannot stop an evolution search run")
        run = _read_json(d / "run.json", {}) or {}
        pid = self._live_pid(run, self._tail(d).events)
        if pid is None:
            raise ValueError("the run is not running")
        os.kill(pid, signal.SIGTERM)
