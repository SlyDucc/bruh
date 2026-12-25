"""Decides who may touch the sandbox world: a running step, a page edit, or a whole-scene save."""

from __future__ import annotations

import contextlib
import threading
import time


class StepGate:
    """The step lock, plus the rules that let page edits and saves go ahead of a running world.

    `guard` is the condition that all sandbox parts share. Never wait for the step lock while holding it.
    """

    def __init__(self, guard: threading.Condition):
        self._guard = guard
        self._step_lock = threading.Lock()
        self._edits_waiting = 0
        self._boundary_waiting = 0
        self._mid_step = False
        self._closed = False

    @property
    def edit_waiting(self) -> bool:
        return self._edits_waiting > 0

    def hold(self) -> threading.Lock:
        """Return the step lock for the stepping thread, which takes no priority over waiting edits."""
        return self._step_lock

    @contextlib.contextmanager
    def edit(self):
        """Hold the step lock for a page edit. It can enter a step between its actions and its physics."""
        with self._guard:
            self._edits_waiting += 1
        try:
            self._step_lock.acquire()
        finally:
            with self._guard:
                self._edits_waiting -= 1
                self._guard.notify_all()
        try:
            yield
        finally:
            self._step_lock.release()

    @contextlib.contextmanager
    def boundary(self):
        """Hold the step lock between two whole steps.

        `edit` can enter a step when the bodies have acted but the cells, tick, and rng key are still from the
        step before.
        """
        with self._guard:
            self._boundary_waiting += 1
        try:
            self._step_lock.acquire()
            while self._mid_step:
                self._step_lock.release()
                time.sleep(0.001)
                self._step_lock.acquire()
        finally:
            with self._guard:
                self._boundary_waiting -= 1
                self._guard.notify_all()
        try:
            yield
        finally:
            self._step_lock.release()

    def yield_between_steps(self) -> None:
        """Let threads that wait for the step lock go first, so a running world stays editable."""
        with self._guard:
            while (self._edits_waiting or self._boundary_waiting) and not self._closed:
                self._guard.wait(0.05)

    def yield_inside_step(self) -> None:
        """Release the step lock inside a step, let waiting edits run, then reacquire it. Caller holds it on entry."""
        self._mid_step = True
        self._step_lock.release()
        try:
            with self._guard:
                while self._edits_waiting and not self._closed:
                    self._guard.wait(0.05)
        finally:
            self._step_lock.acquire()
            self._mid_step = False

    def close(self) -> None:
        """Stop making the stepping thread wait for others, so that it can end."""
        with self._guard:
            self._closed = True
            self._guard.notify_all()
