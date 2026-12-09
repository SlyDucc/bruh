"""The interface of a kind of run. A kind knows how to read its run directories and, if it can, how to run them.

A new kind (a subclass of RunKind in its own module, added to KINDS in `kinds/__init__.py`) implements only what
differs; `Runs` does the rest (names, notes, snapshots, the log tail).
"""

from __future__ import annotations

import dataclasses
import pathlib
import threading


@dataclasses.dataclass
class RunContext:
    root: pathlib.Path  # runs/
    project: pathlib.Path
    python: str
    lock: threading.Lock  # held by everything that writes run.json


class RunKind:
    name: str  # "train", "es": the "kind" of the run's summary
    log_name: str  # the process output in the run directory
    label: str  # for messages: what the dashboard cannot do to this kind

    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def _refuse(self, verb: str) -> ValueError:
        return ValueError(f"the dashboard cannot {verb} {self.label}")

    def detect(self, d: pathlib.Path) -> bool:
        """True if run directory d is a run of this kind."""
        raise NotImplementedError

    def list_context(self):
        """Something every summary of one `Runs.list()` shares, read once (or None)."""
        return None

    def summary(self, d: pathlib.Path, list_ctx) -> dict:
        """The run's state; list_ctx is list_context(), or None when the caller has none."""
        raise NotImplementedError

    def detail(self, d: pathlib.Path) -> dict:
        """The keys this kind adds to the run's details."""
        return {}

    def metrics(self, d: pathlib.Path, since: float) -> list[dict]:
        raise NotImplementedError

    def bench(self, d: pathlib.Path) -> list[dict]:
        raise NotImplementedError

    def start(self, experiment: str | None, options: dict, run_name: str | None) -> str:
        """Launches a new run; returns the run name."""
        raise self._refuse("start")

    def resume(self, d: pathlib.Path, body: dict) -> None:
        raise self._refuse("continue")

    def stop(self, d: pathlib.Path) -> None:
        raise self._refuse("stop")
