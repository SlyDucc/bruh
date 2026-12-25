"""Keeps the run state of the sandbox: paused or running, queued work, speed, and the status text."""

from __future__ import annotations

import threading
from typing import NamedTuple

_FINAL_STATUSES = ("error", "stopped")


class Work(NamedTuple):
    """One frame for the loop: `ticks` of physics only, or `steps` agent steps, queued at control `generation`."""

    generation: int
    ticks: int
    steps: int


class RunControl:
    """Queue page requests for the loop thread, under the `guard` that all sandbox parts share."""

    def __init__(self, guard: threading.Condition, steps_per_tick: int, max_tps: float):
        self._guard = guard
        self._steps_per_tick = steps_per_tick
        self._max_tps = max_tps
        self._paused = True
        self._pending_steps = 0
        self._pending_ticks = 0
        self._stop = False
        self._status = "starting"
        self._error: str | None = None
        self._generation = 0
        self._stepped = False
        self._last_step_ms = 0.0
        self._sps = 0.0

    @property
    def max_tps(self) -> float:
        return self._max_tps

    # ----- requests from the page -----

    def pause(self) -> None:
        with self._guard:
            self._paused = True
            self.refresh_status()

    def resume(self) -> None:
        with self._guard:
            self._paused = False
            self._pending_steps = 0
            self.refresh_status()

    def request_step(self) -> None:
        """Pause and queue one agent step."""
        with self._guard:
            self._paused = True
            self._pending_steps += 1

    def request_ticks(self, count: int) -> None:
        """Queue physics-only ticks."""
        with self._guard:
            self._pending_ticks += count

    def set_speed(self, steps_per_tick: int | None, max_tps: float | None) -> None:
        """Store validated speeds. `None` keeps the current value."""
        with self._guard:
            if steps_per_tick is not None:
                self._steps_per_tick = steps_per_tick
            if max_tps is not None:
                self._max_tps = max_tps

    def refresh_status(self) -> None:
        """Show paused or running at once, without a wait for the loop. A final status stays."""
        with self._guard:
            if self._status not in _FINAL_STATUSES:
                self._status = "paused" if self._paused else self._active_status()

    def _active_status(self) -> str:
        return "running" if self._stepped else "compiling"

    def notify_change(self) -> None:
        """Interrupt the current frame and wake the loop after a page command."""
        with self._guard:
            self._generation += 1
            self._guard.notify_all()

    def stop(self) -> None:
        with self._guard:
            self._stop = True
            self._guard.notify_all()

    # ----- the loop thread -----

    def begin(self) -> None:
        with self._guard:
            self._status = "initializing"

    def fail(self, error: str) -> None:
        with self._guard:
            self._status = "error"
            self._error = error

    def wait_for_work(self) -> Work | None:
        """Block until work is queued and take it. Return None when stopped."""
        with self._guard:
            while not self._stop and self._paused and self._pending_steps == 0 and self._pending_ticks == 0:
                self._status = "paused"
                self._guard.wait()
            if self._stop:
                self._status = "stopped"
                return None
            ticks = steps = 0
            if self._pending_ticks > 0:
                ticks, self._pending_ticks = self._pending_ticks, 0
            elif self._paused:
                self._pending_steps -= 1
                steps = 1
            else:
                steps = self._steps_per_tick
            self._status = self._active_status()
            return Work(self._generation, ticks, steps)

    def interrupted(self, generation: int) -> bool:
        """Return whether a page command or a stop came after `generation`."""
        with self._guard:
            return self._generation != generation or self._stop

    def throttle(self, elapsed: float) -> None:
        """Wait out the rest of a frame that took `elapsed` seconds, to hold `max_tps`. A page command ends the wait."""
        if not self._paused and self._max_tps > 0 and elapsed < 1.0 / self._max_tps:
            with self._guard:
                self._guard.wait(1.0 / self._max_tps - elapsed)

    def record_step(self, elapsed: float) -> None:
        """Update the speed figures with one step that took `elapsed` seconds."""
        rate = 1.0 / max(elapsed, 1e-6)
        with self._guard:
            self._stepped = True
            self._last_step_ms = round(elapsed * 1000.0, 1)
            self._sps = 0.8 * self._sps + 0.2 * rate if self._sps else rate

    def status(self) -> dict:
        """Return the run fields of the page status."""
        with self._guard:
            return {
                "status": self._status,
                "paused": self._paused,
                "last_step_ms": round(float(self._last_step_ms), 1),
                "steps_per_tick": int(self._steps_per_tick),
                "max_tps": float(self._max_tps),
                "steps_per_sec": round(self._sps, 1),
                "error": self._error,
            }
