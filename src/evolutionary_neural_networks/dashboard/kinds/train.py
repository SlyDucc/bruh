"""Runs of the trainer (`evolutionary_neural_networks.train`).

A run directory holds the trainer's files plus:

- run.json: the experiment it came from, the options and command of each launch, the process id, the exit
  code (when this dashboard saw the process end), and the notes.
- train.log: the trainer's output.
"""

from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import threading
import time

from evolutionary_neural_networks.dashboard import options as opts
from evolutionary_neural_networks.dashboard import procs
from evolutionary_neural_networks.dashboard.files import (
    JsonlTail,
    check_name,
    jsonl,
    read_json,
    rewind,
    snapshot_step,
    snapshots,
    write_json,
)
from evolutionary_neural_networks.dashboard.kinds.base import RunKind

MODULE = "evolutionary_neural_networks.train"
TAIL_BYTES = 256 * 1024


def trainer_alive(pid, not_after: float | None) -> bool:
    """True if pid is a running trainer that started no later than `not_after` (Unix time)."""
    return procs.process_alive(pid, not_after, MODULE)


class TrainKind(RunKind):
    name = "train"
    log_name = "train.log"
    label = "a trainer run"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._tails: dict[str, JsonlTail] = {}

    def detect(self, d: pathlib.Path) -> bool:
        return (d / "metrics.jsonl").exists() or (d / "run.json").exists()

    # ----- status -----

    def _tail(self, d: pathlib.Path) -> JsonlTail:
        with self.ctx.lock:
            tail = self._tails.setdefault(d.name, JsonlTail())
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

    def summary(self, d: pathlib.Path, list_ctx) -> dict:
        run = read_json(d / "run.json", {}) or {}
        tail = self._tail(d)
        events, last = tail.events, tail.last()
        start = next((e for e in reversed(events) if e.get("event") == "start"), None)
        bench = jsonl(d / "bench.jsonl", TAIL_BYTES)
        config = read_json(d / "config.json", {}) or {}
        return {
            "name": d.name,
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

    def metrics(self, d: pathlib.Path, since: float) -> list[dict]:
        rows = rewind([r for r in jsonl(d / "metrics.jsonl") if "event" not in r and "step" in r])
        return [r for r in rows if r["step"] > since]

    def bench(self, d: pathlib.Path) -> list[dict]:
        return rewind([r for r in jsonl(d / "bench.jsonl") if "step" in r])

    # ----- changes -----

    def _launch(self, d: pathlib.Path, run: dict, options: dict, from_step: int | None = None) -> None:
        """Starts the trainer for `options` in run directory d and records it in run.json. Call with the lock."""
        argv = [self.ctx.python, "-m", MODULE, *opts.to_argv(options)]
        argv += ["--log-dir", str(d.relative_to(self.ctx.project))]
        env = dict(os.environ)
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(options.get("mem_fraction", opts.MEM_FRACTION["default"]))
        proc = procs.spawn_detached(argv, self.ctx.project, env, d / self.log_name)
        launch = {"time": time.time(), "options": options, "argv": argv[1:]}
        if from_step is not None:
            launch["from_step"] = from_step
        run.setdefault("launches", []).append(launch)
        run["pid"] = proc.pid
        run["exit_code"] = None
        write_json(d / "run.json", run)
        threading.Thread(target=self._wait, args=(d, proc), daemon=True).start()

    def _wait(self, d: pathlib.Path, proc: subprocess.Popen) -> None:
        code = proc.wait()
        with self.ctx.lock:
            run = read_json(d / "run.json", {}) or {}
            if run.get("pid") == proc.pid:
                run["exit_code"] = code
                write_json(d / "run.json", run)

    def start(self, experiment: str | None, options: dict, run_name: str | None) -> str:
        """Launches a new run of the trainer; returns the run name."""
        options = opts.clean(options, self.ctx.project)
        base = check_name(run_name) if run_name else check_name(experiment or "run")
        name = f"{base}-{time.strftime('%Y%m%d-%H%M%S')}"
        with self.ctx.lock:
            d = self.ctx.root / name
            if d.exists():
                raise ValueError(f"run {name} already exists; wait a second and try again")
            d.mkdir(parents=True)
            run = {"experiment": experiment, "created": time.time(), "notes": ""}
            self._launch(d, run, options)
        return name

    def resume(self, d: pathlib.Path, body: dict) -> None:
        """Continues a run that is not running from its newest snapshot, in the same directory."""
        steps = body.get("steps")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a whole number of at least 1")
        events = self._tail(d).events
        with self.ctx.lock:
            run = read_json(d / "run.json", {}) or {}
            if self._live_pid(run, events):
                raise ValueError("the run is still running")
            snaps = snapshots(d)
            if not snaps:
                raise ValueError("the run has no snapshot to continue from")
            launches = run.get("launches") or []
            last = launches[-1].get("options", {}) if launches else {}
            options = {k: v for k, v in last.items() if k not in ("load", "steps")}
            options["load"], options["steps"] = str(snaps[-1].relative_to(self.ctx.project)), steps
            options = opts.clean(options, self.ctx.project)
            self._launch(d, run, options, from_step=snapshot_step(snaps[-1]))

    def stop(self, d: pathlib.Path) -> None:
        """Asks the run to stop (SIGTERM): the trainer saves a snapshot of its last step and exits."""
        run = read_json(d / "run.json", {}) or {}
        pid = self._live_pid(run, self._tail(d).events)
        if pid is None:
            raise ValueError("the run is not running")
        os.kill(pid, signal.SIGTERM)
