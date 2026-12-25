"""Counts JAX compiles in the sandbox and reports their progress to the page."""

from __future__ import annotations

import threading
import time

import jax


class CompileTracker:
    """Wrap functions in counted jits and hold the compile fields of the page status."""

    def __init__(self, guard: threading.Condition):
        self._guard = guard
        self._count = 0
        self._set("idle")

    def _set(self, state: str, label: str = "") -> None:
        """Store the state. A label means that work is in progress, so the clock starts."""
        self._state = state
        self._label = label
        self._started = time.monotonic() if label else None

    def _begin(self, label: str) -> None:
        """Record one XLA trace. Runs inside jitted bodies, so cache hits never reach it."""
        with self._guard:
            self._count += 1
            self._set("compiling", label)

    def _finish(self) -> None:
        with self._guard:
            if self._state == "compiling":
                self._set("ready")

    def jit(self, body, label: str):
        """Return a jit of `body` that counts its traces under `label`."""

        def traced(*args):
            self._begin(label)
            return body(*args)

        jitted = jax.jit(traced)

        def call(*args):
            out = jitted(*args)
            self._finish()
            return out

        return call

    def begin_warmup(self, label: str) -> None:
        with self._guard:
            self._set("warming", label)

    def abandon_warmup(self) -> None:
        with self._guard:
            self._set("idle")

    def status(self) -> dict:
        """Return the compile fields of the page status."""
        with self._guard:
            elapsed = 0.0 if self._started is None else round(time.monotonic() - self._started, 1)
            return {
                "compile_state": self._state,
                "compile_label": self._label,
                "compile_elapsed_s": float(elapsed),
                "compile_count": int(self._count),
            }
