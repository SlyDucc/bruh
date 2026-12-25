"""Publishes sandbox snapshots and metrics rows for the page."""

from __future__ import annotations

import json
import threading
from collections import deque
from typing import NamedTuple

import jax
import numpy as np

from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.agents.bodies import Bodies
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState


class Capture(NamedTuple):
    """The world at one moment, stamped with its publish order and its epoch. `on_host` arrays need no transfer."""

    seq: int
    step: int
    tick: int
    cells: Cells
    bodies: Bodies
    metrics: dict | None
    on_host: bool
    epoch: int


class SandboxPublisher:
    """Own the latest page snapshot, the metrics rows, and the epoch that marks each new world."""

    def __init__(self, state: SandboxState, guard: threading.Condition, history_len: int):
        self._state = state
        self._guard = guard
        self._empty_mask = np.asarray(state.chem.empty, dtype=bool)
        self._history: deque[dict] = deque(maxlen=history_len)
        self._epoch = 0
        self._captured_seq = 0
        self._published_seq = 0
        self._version = 0
        self._snapshot_json = b""

    @property
    def epoch(self) -> int:
        return self._epoch

    def start_epoch(self, *, keep_until_step: int = -1) -> None:
        """Mark a replaced world, so that the page drops its selection. Drop the rows after `keep_until_step`."""
        with self._guard:
            rows = [row for row in self._history if row["step"] <= keep_until_step]
            self._history.clear()
            self._history.extend(rows)
            self._epoch += 1

    def latest(self, since_version: int = -1) -> tuple[int, bytes | None]:
        """Return (version, JSON) of the latest snapshot, or (version, None) if the caller has it."""
        with self._guard:
            if self._version == since_version or not self._snapshot_json:
                return self._version, None
            return self._version, self._snapshot_json

    def history(self, since_step: int = -1) -> list[dict]:
        """Return metrics rows with step greater than `since_step`."""
        with self._guard:
            return [row for row in self._history if row["step"] > since_step]

    def capture(self, metrics: dict | None = None, *, on_host: bool = False) -> Capture:
        """Snapshot the publish inputs under the step lock and stamp them with the next sequence and epoch."""
        with self._guard:
            self._captured_seq += 1
            seq, epoch = self._captured_seq, self._epoch
        state = self._state
        return Capture(seq, state.step, state.tick, state.cells, state.bodies, metrics, on_host, epoch)

    def _add_row(self, row: dict, epoch: int) -> None:
        """Add one metrics row in step order, unless its world is gone or its step has a row. Caller holds `_guard`."""
        if epoch != self._epoch or any(r["step"] == row["step"] for r in self._history):
            return
        if not self._history or row["step"] >= self._history[-1]["step"]:
            self._history.append(row)
            return
        rows = sorted([*self._history, row], key=lambda item: item["step"])
        self._history.clear()
        self._history.extend(rows)

    def record_metrics(self, captured: Capture) -> None:
        """Record only the metrics row of one captured step, for a step that a later one in its frame supersedes."""
        metrics = captured.metrics or {}
        if any(isinstance(v, jax.Array) for v in metrics.values()):
            metrics = dict(zip(metrics, jax.device_get(tuple(metrics.values())), strict=True))
        row = render.metrics_row(captured.step, captured.tick, metrics)
        with self._guard:
            self._add_row(row, captured.epoch)

    def publish(self, captured: Capture) -> None:
        """Encode one captured state outside the step lock and store it unless a newer publish landed.

        Keep same-epoch metrics even if an edit has already published a newer snapshot.
        """
        cells, bodies, metrics = captured.cells, captured.bodies, captured.metrics
        if not captured.on_host:
            cells, bodies, metrics = _to_host(cells, bodies, metrics)
        payload = render.encode_host_snapshot(captured.step, captured.tick, cells, bodies, self._empty_mask)
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        row = render.metrics_row(payload["step"], payload["tick"], metrics) if metrics is not None else None
        with self._guard:
            if row is not None:
                self._add_row(row, captured.epoch)
            if captured.seq < self._published_seq:
                return
            self._published_seq = captured.seq
            self._snapshot_json = data
            self._version += 1


def _to_host(cells: Cells, bodies: Bodies, metrics: dict | None) -> tuple[Cells, Bodies, dict | None]:
    """Fetch in one transfer what `encode_host_snapshot` reads: the material, the overlay fields, and the bodies."""
    arrays = (cells.material, cells.temp, cells.light, cells.odor, cells.sound, bodies)
    if metrics is not None and any(isinstance(v, jax.Array) for v in metrics.values()):
        arrays, values = jax.device_get((arrays, tuple(metrics.values())))
        metrics = dict(zip(metrics, values, strict=True))
    else:
        arrays = jax.device_get(arrays)
    material, temp, light, odor, sound, bodies = arrays
    host_cells = Cells(
        material=material,
        temp=temp,
        charge=cells.charge,
        burn=cells.burn,
        age=cells.age,
        light=light,
        odor=odor,
        sound=sound,
    )
    return host_cells, bodies, metrics
