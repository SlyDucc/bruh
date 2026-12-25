"""Answers page reads: status, info, cell details, and agent senses."""

from __future__ import annotations

import math
import threading

import jax
import numpy as np

from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.sandbox import PASS_NAMES, agent_vision_mask, inspect_cell
from evolutionary_neural_networks.viewer.limits import MAX_STEPS_PER_TICK, check_int
from evolutionary_neural_networks.viewer.sandbox.compile_tracker import CompileTracker
from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.run_control import RunControl
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState


def _preset_names() -> list[str]:
    # Loads on first use: `presets` pulls in the brain and scenario packages.
    from evolutionary_neural_networks.viewer.sandbox.presets import PRESET_NAMES

    return list(PRESET_NAMES)


def _jsonable(value):
    """Recursively convert arrays and scalars to strict JSON values (non-finite floats become None)."""
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


class SandboxView:
    """Build the read-only page answers of `SandboxSimulation` from the parts that own the facts."""

    def __init__(
        self,
        state: SandboxState,
        run: RunControl,
        compiles: CompileTracker,
        publisher: SandboxPublisher,
        guard: threading.Condition,
    ):
        self._state = state
        self._run = run
        self._compiles = compiles
        self._publisher = publisher
        self._guard = guard
        self._device = "gpu" if jax.default_backend() in ("gpu", "cuda", "rocm") else "cpu"

    def info(self) -> dict:
        """Return the fixed facts about this sandbox world for the page."""
        state = self._state
        return {
            "kind": "matter",
            "sandbox": True,
            "shape": list(state.shape),
            "layout": "zyx",
            "top_layout": "zx",
            "device": self._device,
            "cell_size_m": float(state.grid.cell_size_m),
            "tick_s": float(state.grid.tick_s),
            "physics_ticks": state.physics_ticks,
            "num_agents": state.capacity,
            "seed": state.seed,
            "max_steps_per_tick": MAX_STEPS_PER_TICK,
            "max_tps": float(self._run.max_tps),
            "overlays": list(render.OVERLAY_NAMES),
            "state_names": list(render.STATE_NAMES),
            "palette": render.palette_info(state.chem),
            "pass_names": list(PASS_NAMES),
            "presets": _preset_names(),
            "agent_kinds": state.agent_kinds(),
            "has_genome": state.has_genome,
        }

    def status(self) -> dict:
        """Return the current run status for the page.

        The run and compile fields are from one moment. The world fields can be from the middle of a step commit.
        """
        with self._guard:
            return {
                **self._run.status(),
                **self._compiles.status(),
                **self._state.status(),
                "epoch": self._publisher.epoch,
                "device": self._device,
            }

    def inspect_cell(self, x: int, y: int, z: int) -> dict:
        """Return every field of one cell plus its neighbor reactions."""
        return _jsonable(inspect_cell(self._state.cells, self._state.chem, int(x), int(y), int(z)))

    def agent_senses(self, slot: int) -> dict:
        """Return the vision mask dict for one agent slot as strict JSON values."""
        state = self._state
        slot = check_int(slot, 0, state.capacity - 1, "slot")
        return _jsonable(agent_vision_mask(state.cells, state.bodies, state.chem, state.body_cfg, slot))
