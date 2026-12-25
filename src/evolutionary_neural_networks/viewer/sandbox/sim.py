"""Builds the sandbox simulation from its parts and gives the server one interface to it."""

import threading
import time

from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.viewer.limits import MAX_SEED, MAX_STEPS_PER_TICK, check_int, check_tps
from evolutionary_neural_networks.viewer.sandbox.brain_runner import SandboxBrainRunner
from evolutionary_neural_networks.viewer.sandbox.compile_tracker import CompileTracker
from evolutionary_neural_networks.viewer.sandbox.controls import SandboxControls
from evolutionary_neural_networks.viewer.sandbox.loop import SandboxLoop
from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.run_control import RunControl
from evolutionary_neural_networks.viewer.sandbox.runner import SandboxRunner
from evolutionary_neural_networks.viewer.sandbox.settings import (
    DEFAULT_CAPACITY_FLOOR,
    DEFAULT_MAX_TPS,
    DEFAULT_PHYSICS_TICKS,
    DEFAULT_SHAPE,
    DEFAULT_STEPS_PER_TICK,
    MAX_PHYSICS_TICKS,
    SandboxSimConfig,
)
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState
from evolutionary_neural_networks.viewer.sandbox.step_gate import StepGate
from evolutionary_neural_networks.viewer.sandbox.view import SandboxView

__all__ = [
    "MAX_PHYSICS_TICKS",
    "MAX_SEED",
    "MAX_STEPS_PER_TICK",
    "DEFAULT_STEPS_PER_TICK",
    "DEFAULT_MAX_TPS",
    "DEFAULT_CAPACITY_FLOOR",
    "DEFAULT_PHYSICS_TICKS",
    "DEFAULT_SHAPE",
    "SandboxSimConfig",
    "SandboxSimulation",
    "SandboxState",
]


class SandboxSimulation:
    """Public entry point for one simulation and its worker threads. It builds the parts and connects them."""

    def __init__(self, config: SandboxSimConfig, *, chem: Chemistry | None = None, history_len: int = 2000):
        """Build the initial scene. No compile, no thread start."""
        steps_per_tick = check_int(config.steps_per_tick, 1, MAX_STEPS_PER_TICK, "steps_per_tick")
        guard = threading.Condition()  # One reentrant lock for all parts, so that a status shows one moment.
        self._state = SandboxState(config, chem=chem)
        self._gate = StepGate(guard)
        self._run = RunControl(guard, steps_per_tick, check_tps(config.max_tps))
        self._compiles = CompileTracker(guard)
        self._publisher = SandboxPublisher(self._state, guard, history_len)
        self._brains = SandboxBrainRunner(self._state, self._compiles)
        self._runner = SandboxRunner(self._state, self._gate, self._run, self._compiles, self._brains, self._publisher)
        self._loop = SandboxLoop(self._gate, self._run, self._runner, self._publisher)
        self._view = SandboxView(self._state, self._run, self._compiles, self._publisher, guard)
        self._controls = SandboxControls(
            self._state, self._gate, self._run, self._publisher, self._view, guard, fluid_flow=config.fluid_flow
        )
        self._want_warmup = bool(config.warmup)
        self._thread = threading.Thread(target=self._loop.run, name="sandbox-sim", daemon=True)
        self._warmup_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start warmup (if configured) and the background simulation thread.

        Warmup starts here, not in `__init__`, so a caller can import a scene
        first and the background compile dry-runs the imported world.
        """
        if self._want_warmup and self._warmup_thread is None:
            self._warmup_thread = threading.Thread(target=self._runner.warm_up, name="sandbox-warmup", daemon=True)
            self._warmup_thread.start()
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Ask the threads to stop and wait up to `timeout` seconds in total for them."""
        deadline = None if timeout is None else time.monotonic() + timeout
        self._run.stop()
        self._gate.close()
        self._thread.join(timeout)
        if self._warmup_thread is not None:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._warmup_thread.join(remaining)

    def control(self, cmd):
        return self._controls.control(cmd)

    def step_once(self, publish=True):
        return self._runner.step_once(publish)

    def info(self):
        return self._view.info()

    def status(self):
        return self._view.status()

    def history(self, since_step=-1):
        return self._publisher.history(since_step)

    def state(self, since_version=-1):
        return self._publisher.latest(since_version)

    def agent_senses(self, slot):
        return self._view.agent_senses(slot)

    def inspect_cell(self, x, y, z):
        return self._view.inspect_cell(x, y, z)

    def reset_state(self, seed=None):
        return self._controls.reset_state(seed)

    def import_scene_bytes(self, raw):
        return self._controls.import_scene_bytes(raw)

    def export_scene_bytes(self):
        return self._controls.export_scene_bytes()
