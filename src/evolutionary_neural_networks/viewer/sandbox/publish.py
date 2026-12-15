"""Publishes sandbox snapshots and runs the simulation thread loop."""

from __future__ import annotations

import json
import time
import traceback

import jax

from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.cells import Cells


class SandboxPublisher:
    """Snapshot capture/publish and the background step loop for `SandboxSimulation`."""

    def __init__(self, state):
        self._state = state

    def _capture_publish(self, metrics: dict | None, *, from_host: bool = False):
        """Snapshot the publish inputs under the step lock and stamp them with the next sequence and epoch."""
        with self._state._lock:
            self._state._pub_seq += 1
            seq = self._state._pub_seq
            epoch = int(self._state._epoch)
        return (
            seq,
            int(self._state._step),
            int(self._state._tick),
            self._state._cells,
            self._state._bodies,
            metrics,
            from_host,
            epoch,
        )

    def _append_history_row(self, row: dict) -> None:
        """Append one metrics row in step order. Caller holds `_lock` and has deduped by step."""
        if not self._state._history or row["step"] >= self._state._history[-1]["step"]:
            self._state._history.append(row)
            return
        rows = sorted([*self._state._history, row], key=lambda item: item["step"])
        self._state._history.clear()
        self._state._history.extend(rows)

    def _record_metrics_captured(self, captured) -> None:
        """Record only the metrics row of one captured step, for a step that a later one in its frame supersedes."""
        _seq, step, tick, _cells, _bodies, metrics, _from_host, epoch = captured
        if any(isinstance(v, jax.Array) for v in metrics.values()):
            metrics = dict(zip(metrics, jax.device_get(tuple(metrics.values())), strict=True))
        row = render.metrics_row(step, tick, metrics)
        with self._state._lock:
            if epoch == self._state._epoch and all(r["step"] != row["step"] for r in self._state._history):
                self._append_history_row(row)

    def _publish_captured(self, captured) -> None:
        """Encode one captured state outside the step lock and store it unless a newer publish landed.

        Keep same-epoch metrics even if an edit has already published a newer snapshot.
        Reset captures are already on the host.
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
        payload = render.encode_host_snapshot(step, tick, host_cells, host_bodies, self._state._empty_mask)
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        row = render.metrics_row(payload["step"], payload["tick"], host_metrics) if host_metrics is not None else None
        with self._state._lock:
            if (
                row is not None
                and epoch == self._state._epoch
                and all(r["step"] != row["step"] for r in self._state._history)
            ):
                self._append_history_row(row)
            if seq < self._state._pub_published_seq:
                return
            self._state._pub_published_seq = seq
            self._state._snapshot_json = data
            self._state._version += 1

    def _publish(self, metrics: dict | None) -> None:
        """Encode the current cells and bodies as the latest viewer snapshot (compatibility shim)."""
        self._publish_captured(self._capture_publish(metrics))

    def _loop(self) -> None:
        try:
            with self._state._lock:
                self._state._status = "initializing"
            # The CLI can import a running scene before the thread starts (test_sandbox_flow.py).
            with self._state._step_lock:
                initial = self._capture_publish(None)
            self._publish_captured(initial)
            while True:
                ready = self._wait_until_ready()
                if ready is None:
                    return
                seed, gen, ticks, steps = ready
                if seed is not None:
                    self._state.reset_state(seed)
                    continue
                self._step_iteration(gen, ticks, steps)
        except Exception:
            with self._state._lock:
                self._state._status = "error"
                self._state._error = traceback.format_exc(limit=5)
            raise

    def _wait_until_ready(self):
        """Block until work is queued. Return (seed, gen, ticks, steps), or None when stopped."""
        with self._state._wake:
            while (
                not self._state._stop
                and self._state._reset_seed is None
                and self._state._paused
                and self._state._pending_steps == 0
                and self._state._pending_ticks == 0
            ):
                self._state._status = "paused"
                self._state._wake.wait()
            if self._state._stop:
                self._state._status = "stopped"
                return None
            seed, self._state._reset_seed = self._state._reset_seed, None
            gen = self._state._control_gen
            ticks = 0
            steps = 0
            if seed is None and self._state._pending_ticks > 0:
                ticks = self._state._pending_ticks
                self._state._pending_ticks = 0
            elif seed is None and self._state._paused and self._state._pending_steps > 0:
                self._state._pending_steps -= 1
                steps = 1
            elif seed is None and not self._state._paused:
                steps = self._state._steps_per_tick
            self._state._status = "running" if self._state._compiled else "compiling"
            return (seed, gen, ticks, steps)

    def _step_iteration(self, gen: int, ticks: int, steps: int) -> None:
        """Run one queued frame of physics ticks or agent steps, publish its last state, then throttle to `max_tps`."""
        started = time.perf_counter()
        if ticks:
            self._state.runner._physics_once(ticks)
        else:
            for index in range(steps):
                self._state._yield_to_edits()
                last = index == steps - 1
                if not self._state.runner.step_once(publish=last) or last:
                    break
                with self._state._lock:
                    interrupted = self._state._control_gen != gen or self._state._stop
                if interrupted:
                    with self._state._step_lock:
                        captured = self._capture_publish(None)
                    self._publish_captured(captured)
                    break
        elapsed = time.perf_counter() - started
        if not self._state._paused and self._state._max_tps > 0 and elapsed < 1.0 / self._state._max_tps:
            with self._state._wake:
                self._state._wake.wait(1.0 / self._state._max_tps - elapsed)
