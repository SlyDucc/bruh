"""Runs the background thread loop that steps the sandbox."""

from __future__ import annotations

import time
import traceback


class SandboxLoop:
    """Wait for queued work, run it, and throttle to `max_tps`."""

    def __init__(self, state):
        self._state = state

    def run(self) -> None:
        """Publish the first snapshot, then run queued work until the sandbox stops."""
        try:
            with self._state._lock:
                self._state._status = "initializing"
            # The CLI can import a running scene before the thread starts (test_sandbox_flow.py).
            with self._state._step_lock:
                initial = self._state.publisher._capture_publish(None)
            self._state.publisher._publish_captured(initial)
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
                        captured = self._state.publisher._capture_publish(None)
                    self._state.publisher._publish_captured(captured)
                    break
        elapsed = time.perf_counter() - started
        if not self._state._paused and self._state._max_tps > 0 and elapsed < 1.0 / self._state._max_tps:
            with self._state._wake:
                self._state._wake.wait(1.0 / self._state._max_tps - elapsed)
