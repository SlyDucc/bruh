"""Publishes sandbox snapshots and runs the simulation thread loop."""

from __future__ import annotations

import json
import time
import traceback

import jax

from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.cells import Cells


class SandboxPublishMixin:
    """Snapshot capture/publish and the background step loop for `SandboxSimulation`."""

    def _capture_publish(self, metrics: dict | None, *, from_host: bool = False):
        """Snapshot the publish inputs under the step lock and stamp them with the next sequence and epoch."""
        with self._lock:
            self._pub_seq += 1
            seq = self._pub_seq
            epoch = int(self._epoch)
        return (seq, int(self._step), int(self._tick), self._cells, self._bodies, metrics, from_host, epoch)

    def _append_history_row(self, row: dict) -> None:
        """Append one metrics row in step order. Caller holds `_lock` and has deduped by step."""
        if not self._history or row["step"] >= self._history[-1]["step"]:
            self._history.append(row)
            return
        rows = sorted([*self._history, row], key=lambda item: item["step"])
        self._history.clear()
        self._history.extend(rows)

    def _record_metrics_captured(self, captured) -> None:
        """Record only the metrics row of one captured step, for a step that a later one in its frame supersedes."""
        _seq, step, tick, _cells, _bodies, metrics, _from_host, epoch = captured
        if any(isinstance(v, jax.Array) for v in metrics.values()):
            metrics = dict(zip(metrics, jax.device_get(tuple(metrics.values())), strict=True))
        row = render.metrics_row(step, tick, metrics)
        with self._lock:
            if epoch == self._epoch and all(r["step"] != row["step"] for r in self._history):
                self._append_history_row(row)

    def _publish_captured(self, captured) -> None:
        """Encode one captured state outside the step lock and store it unless a newer publish landed.

        One batched `device_get` pulls every field the snapshot needs (plus
        metrics); the monotonic sequence guard under `_lock` stops an older
        loop-step encode from overwriting a newer edit or reset snapshot.
        A stale same-epoch capture still contributes its metrics row (deduped
        by step), so a superseding edit publish cannot lose a step's history.
        Host captures (reset) skip the device copy entirely.
        """
        seq, step, tick, cells, bodies, metrics, from_host, epoch = captured
        if from_host:
            host_cells, host_bodies, host_metrics = cells, bodies, metrics
        else:
            device_metrics = metrics is not None and any(isinstance(v, jax.Array) for v in metrics.values())
            if device_metrics:
                material, temp, light, odor, sound, host_bodies, m_alive, m_energy, m_health = jax.device_get(
                    (
                        cells.material,
                        cells.temp,
                        cells.light,
                        cells.odor,
                        cells.sound,
                        bodies,
                        metrics["alive_count"],
                        metrics["energy_mean"],
                        metrics["health_mean"],
                    )
                )
                host_metrics = {"alive_count": m_alive, "energy_mean": m_energy, "health_mean": m_health}
            else:
                material, temp, light, odor, sound, host_bodies = jax.device_get(
                    (cells.material, cells.temp, cells.light, cells.odor, cells.sound, bodies)
                )
                host_metrics = metrics
            # `encode_host_snapshot` reads only material and the overlay fields.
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
        payload = render.encode_host_snapshot(step, tick, host_cells, host_bodies, self._empty_mask)
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        row = render.metrics_row(payload["step"], payload["tick"], host_metrics) if host_metrics is not None else None
        with self._lock:
            if row is not None and epoch == self._epoch and all(r["step"] != row["step"] for r in self._history):
                self._append_history_row(row)
            if seq < self._pub_published_seq:
                return
            self._pub_published_seq = seq
            self._snapshot_json = data
            self._version += 1

    def _publish(self, metrics: dict | None) -> None:
        """Encode the current cells and bodies as the latest viewer snapshot (compatibility shim)."""
        self._publish_captured(self._capture_publish(metrics))

    def _loop(self) -> None:
        try:
            with self._lock:
                self._status = "initializing"
            self.reset_state(self._seed)
            while True:
                ready = self._wait_until_ready()
                if ready is None:
                    return
                seed, gen, ticks, steps = ready
                if seed is not None:
                    self.reset_state(seed)
                    continue
                self._step_iteration(gen, ticks, steps)
        except Exception:
            with self._lock:
                self._status = "error"
                self._error = traceback.format_exc(limit=5)
            raise

    def _wait_until_ready(self):
        """Block until work is queued. Return (seed, gen, ticks, steps), or None when stopped."""
        with self._wake:
            while (
                not self._stop
                and self._reset_seed is None
                and self._paused
                and self._pending_steps == 0
                and self._pending_ticks == 0
            ):
                self._status = "paused"
                self._wake.wait()
            if self._stop:
                self._status = "stopped"
                return None
            seed, self._reset_seed = self._reset_seed, None
            gen = self._control_gen
            ticks = 0
            steps = 0
            if seed is None and self._pending_ticks > 0:
                ticks = self._pending_ticks
                self._pending_ticks = 0
            elif seed is None and self._paused and self._pending_steps > 0:
                self._pending_steps -= 1
                steps = 1
            elif seed is None and not self._paused:
                steps = self._steps_per_tick
            self._status = "running" if self._compiled else "compiling"
            return (seed, gen, ticks, steps)

    def _step_iteration(self, gen: int, ticks: int, steps: int) -> None:
        """Run one queued frame of physics ticks or agent steps, publish its last state once, then throttle to `max_tps`."""
        started = time.perf_counter()
        if ticks:
            self._physics_once(ticks)
        else:
            for index in range(steps):
                self._yield_to_edits()
                last = index == steps - 1
                if not self.step_once(publish=last) or last:
                    break
                with self._lock:
                    interrupted = self._control_gen != gen or self._stop
                if interrupted:
                    with self._step_lock:
                        captured = self._capture_publish(None)
                    self._publish_captured(captured)
                    break
        elapsed = time.perf_counter() - started
        if not self._paused and self._max_tps > 0 and elapsed < 1.0 / self._max_tps:
            with self._wake:
                self._wake.wait(1.0 / self._max_tps - elapsed)
