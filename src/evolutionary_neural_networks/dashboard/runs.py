"""Runs: the directories in runs/. Each belongs to a kind (see kinds/), which does what differs between kinds.

Runs are separate processes in their own session, so they keep running when the dashboard stops.
"""

from __future__ import annotations

import pathlib
import sys
import threading

from evolutionary_neural_networks.dashboard.files import NAME, check_name, read_json, snapshots, tail_text, write_json
from evolutionary_neural_networks.dashboard.kinds import RunContext, RunKind, build_kinds


class Runs:
    def __init__(self, root: pathlib.Path, project: pathlib.Path, python: str = sys.executable):
        self.root = root
        self.project = project
        self.python = python
        self._lock = threading.Lock()
        self._kinds = build_kinds(RunContext(root, project, python, self._lock))

    def _find(self, name: str) -> tuple[RunKind, pathlib.Path]:
        """The kind and directory of run `name`; KeyError if there is no such run."""
        path = self.root / check_name(name)
        if not path.is_dir():
            raise KeyError(name)
        for kind in self._kinds:
            if kind.detect(path):
                return kind, path
        raise KeyError(name)

    def summary(self, name: str, list_ctx=None) -> dict:
        """The run's state; `list_ctx` is the kind's list_context(), when the caller has it."""
        kind, d = self._find(name)
        return kind.summary(d, list_ctx)

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        out = []
        contexts = {kind.name: kind.list_context() for kind in self._kinds}
        for d in self.root.iterdir():
            if not (d.is_dir() and NAME.match(d.name)):
                continue
            kind = next((k for k in self._kinds if k.detect(d)), None)
            if kind is None:
                continue
            try:
                out.append(kind.summary(d, contexts[kind.name]))
            except (KeyError, OSError):
                continue
        return sorted(out, key=lambda r: r["created"] or 0, reverse=True)

    def detail(self, name: str) -> dict:
        kind, d = self._find(name)
        return {
            **kind.summary(d, None),
            "run": read_json(d / "run.json", {}) or {},
            "config": read_json(d / "config.json", {}) or {},
            "snapshots": [str(p.relative_to(self.project)) for p in snapshots(d)],
            "genome_files": [
                str((d / f).relative_to(self.project)) for f in ("genomes-best.npz", "genomes.npz") if (d / f).is_file()
            ],
            **kind.detail(d),
        }

    def metrics(self, name: str, since: float = -1) -> list[dict]:
        kind, d = self._find(name)
        return kind.metrics(d, since)

    def bench(self, name: str) -> list[dict]:
        kind, d = self._find(name)
        return kind.bench(d)

    def log(self, name: str, lines: int = 200) -> str:
        kind, d = self._find(name)
        inside = d / kind.log_name
        if inside.exists():
            return tail_text(inside, lines)
        # Some ES launches write runs/<name>.es.log beside the run folder instead of inside it.
        return tail_text(d.parent / f"{d.name}.{kind.log_name}", lines)

    # ----- changes -----

    def set_notes(self, name: str, notes: str) -> None:
        _, d = self._find(name)
        with self._lock:
            run = read_json(d / "run.json", {}) or {}
            run["notes"] = str(notes)[:20_000]
            write_json(d / "run.json", run)

    def start(self, experiment: str | None, options: dict, run_name: str | None = None, kind: str = "train") -> str:
        """Launches a new run of the given kind; returns the run name."""
        found = next((k for k in self._kinds if k.name == kind), None)
        if found is None:
            raise ValueError(f"unknown kind of run: {kind!r}")
        return found.start(experiment, options, run_name)

    def resume(self, name: str, steps: int) -> None:
        """Continues a run that is not running from its newest snapshot, in the same directory."""
        kind, d = self._find(name)
        kind.resume(d, {"steps": steps})

    def stop(self, name: str) -> None:
        kind, d = self._find(name)
        kind.stop(d)
