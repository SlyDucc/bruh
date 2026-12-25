"""Runs the background thread loop that steps the sandbox."""

from __future__ import annotations

import time
import traceback

from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.run_control import RunControl, Work
from evolutionary_neural_networks.viewer.sandbox.runner import SandboxRunner
from evolutionary_neural_networks.viewer.sandbox.step_gate import StepGate


class SandboxLoop:
    """Wait for queued work, run it, and throttle to `max_tps`."""

    def __init__(self, gate: StepGate, run: RunControl, runner: SandboxRunner, publisher: SandboxPublisher):
        self._gate = gate
        self._run = run
        self._runner = runner
        self._publisher = publisher

    def run(self) -> None:
        """Publish the first snapshot, then run queued work until the sandbox stops."""
        try:
            self._run.begin()
            # The CLI can import a running scene before the thread starts (test_sandbox_flow.py).
            self._publish_current()
            while (work := self._run.wait_for_work()) is not None:
                self._run_frame(work)
        except Exception:
            self._run.fail(traceback.format_exc(limit=5))
            raise

    def _publish_current(self) -> None:
        with self._gate.hold():
            captured = self._publisher.capture()
        self._publisher.publish(captured)

    def _run_frame(self, work: Work) -> None:
        """Run one queued frame of physics ticks or agent steps, publish its last state, then throttle to `max_tps`."""
        started = time.perf_counter()
        if work.ticks:
            self._runner.run_ticks_once(work.ticks)
        for index in range(work.steps):
            self._gate.yield_between_steps()
            last = index == work.steps - 1
            if not self._runner.step_once(publish=last) or last:
                break
            if self._run.interrupted(work.generation):
                self._publish_current()
                break
        self._run.throttle(time.perf_counter() - started)
