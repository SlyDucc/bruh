"""Expose the sandbox viewer interface through collaborators sharing one state."""

import threading
import time

from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.viewer.sandbox.controls import MAX_PHYSICS_TICKS, MAX_SEED
from evolutionary_neural_networks.viewer.sandbox.owner import SandboxState
from evolutionary_neural_networks.viewer.sandbox.settings import (
    DEFAULT_CAPACITY_FLOOR,
    DEFAULT_MAX_TPS,
    DEFAULT_PHYSICS_TICKS,
    DEFAULT_SHAPE,
    DEFAULT_STEPS_PER_TICK,
    SandboxSimConfig,
)
from evolutionary_neural_networks.viewer.sandbox.state import MAX_STEPS_PER_TICK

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
    """Public entry point for one simulation and its worker threads."""

    def __init__(self, config: SandboxSimConfig, *, chem: Chemistry | None = None, history_len: int = 2000):
        self._state = SandboxState(config, chem=chem, history_len=history_len)

    def start(self) -> None:
        """Start warmup (if configured) and the background simulation thread.

        Warmup starts here, not in `__init__`, so a caller can import a scene
        first and the background compile dry-runs the imported world.
        """
        if self._state._want_warmup and self._state._warmup_thread is None:
            self._state._warmup_thread = threading.Thread(
                target=self._state.view._warmup_run, name="sandbox-warmup", daemon=True
            )
            self._state._warmup_thread.start()
        self._state._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Ask the threads to stop and wait up to `timeout` seconds in total for them."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._state._wake:
            self._state._stop = True
            self._state._wake.notify_all()
        self._state._thread.join(timeout)
        if self._state._warmup_thread is not None:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._state._warmup_thread.join(remaining)

    def control(self, cmd):
        return self._state.controls.control(cmd)

    def step_once(self, publish=True):
        return self._state.runner.step_once(publish)

    def info(self):
        return self._state.view.info()

    def status(self):
        return self._state.view.status()

    def history(self, since_step=-1):
        return self._state.view.history(since_step)

    def state(self, since_version=-1):
        return self._state.view.state(since_version)

    def agent_senses(self, slot):
        return self._state.view.agent_senses(slot)

    def inspect_cell(self, x, y, z):
        return self._state.view.inspect_cell(x, y, z)

    def reset_state(self, seed=None):
        return self._state.reset_state(seed)

    def import_scene_bytes(self, raw):
        return self._state.import_scene_bytes(raw)

    def export_scene_bytes(self):
        return self._state.export_scene_bytes()
