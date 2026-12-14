"""Holds sandbox status, info, reads, compile telemetry, and warmup for the simulation."""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter import render

MAX_STEPS_PER_TICK = 64


def _check_int(value, lo: int, hi: int, name: str) -> int:
    """Validate that `value` is a non-boolean integer within `[lo, hi]`."""
    if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer from {lo} to {hi}")
    return int(value)


_FALLBACK_PASS_NAMES = ("move", "support", "react", "heat", "fire", "charge", "life", "fields")
_FALLBACK_PRESETS = (
    "empty",
    "ecosystem",
    "building",
    "step_up",
    "water_cycle",
    "fire_cycle",
    "plant_cycle",
    "support_collapse",
    "powder_flow",
)
_FALLBACK_AGENT_KINDS = (
    "random",
    "reactive",
    "wait_near_water",
    "chain",
    "fixed",
    "adaptive",
    "dam_builder",
    "step_builder",
)


def _pass_names() -> list[str]:
    try:
        from evolutionary_neural_networks.matter.sandbox import PASS_NAMES

        return list(PASS_NAMES)
    except (ImportError, AttributeError):
        return list(_FALLBACK_PASS_NAMES)


def _preset_names() -> list[str]:
    try:
        from evolutionary_neural_networks.viewer.sandbox.presets import PRESET_NAMES

        return list(PRESET_NAMES)
    except (ImportError, AttributeError):
        return list(_FALLBACK_PRESETS)


def _registry_agent_kinds() -> list[str]:
    try:
        from evolutionary_neural_networks.viewer.sandbox.presets import AGENT_KINDS

        return list(AGENT_KINDS)
    except (ImportError, AttributeError):
        return list(_FALLBACK_AGENT_KINDS)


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
    """Status reads, compile telemetry, and warmup for `SandboxSimulation`."""

    def __init__(self, state):
        self._state = state

    def _compile_begin(self, label: str) -> None:
        """Record one XLA trace/compile. Runs inside jitted bodies, so cache hits never reach it."""
        with self._state._lock:
            self._state._compile_count += 1
            self._state._compile_state = "compiling"
            self._state._compile_label = label
            self._state._compile_started = time.monotonic()

    def _compile_finish(self) -> None:
        """Mark the latest compile done after its counted call returns."""
        with self._state._lock:
            if self._state._compile_state == "compiling":
                self._state._compile_state = "ready"
                self._state._compile_label = ""
                self._state._compile_started = None

    def _make_counted_jit(self, body, label: str):
        """Wrap `body` in a jit that counts traces in `_compile_begin` and settles state on return."""

        def traced(*args):
            self._compile_begin(label)
            return body(*args)

        jitted = jax.jit(traced)

        def call(*args):
            out = jitted(*args)
            self._compile_finish()
            return out

        return call

    def _warmup_run(self) -> None:
        """Compile and dry-run the physics jit for one tick in the background without touching sim state."""
        cells = self._state._cells
        shape = tuple(int(s) for s in cells.material.shape)
        with self._state._lock:
            self._state._compile_state = "warming"
            self._state._compile_label = "physics"
            self._state._compile_started = time.monotonic()
        try:
            fn = self._state.runner._get_physics_fn(shape)
            out = fn(cells, jax.random.PRNGKey(self._state._seed), jnp.asarray(0, jnp.int32), jnp.asarray(1, jnp.int32))
            jax.block_until_ready(out)
        except Exception:
            with self._state._lock:
                self._state._compile_state = "idle"
                self._state._compile_label = ""
                self._state._compile_started = None

    @property
    def _has_genome(self) -> bool:
        return self._state._loaded_genome is not None

    def _agent_kind_names(self) -> list[str]:
        kinds = _registry_agent_kinds()
        if self._has_genome and "genome" not in kinds:
            kinds.append("genome")
        return kinds

    def info(self) -> dict:
        """Return the fixed facts about this sandbox world for the page."""
        shape = [int(size) for size in np.asarray(self._state._cells.material).shape]
        return {
            "kind": "matter",
            "sandbox": True,
            "shape": shape,
            "layout": "zyx",
            "top_layout": "zx",
            "device": self._state._device,
            "cell_size_m": float(self._state._grid.cell_size_m),
            "tick_s": float(self._state._grid.tick_s),
            "physics_ticks": int(self._state._physics_ticks),
            "num_agents": int(self._state._capacity),
            "seed": int(self._state._seed),
            "max_steps_per_tick": MAX_STEPS_PER_TICK,
            "max_tps": float(self._state._max_tps),
            "overlays": list(render.OVERLAY_NAMES),
            "state_names": list(render.STATE_NAMES),
            "palette": render.palette_info(self._state._chem),
            "pass_names": _pass_names(),
            "presets": _preset_names(),
            "agent_kinds": self._agent_kind_names(),
            "has_genome": bool(self._has_genome),
        }

    def status(self) -> dict:
        """Return the current run status for the page."""
        with self._state._lock:
            return self._status_locked()

    def state(self, since_version: int = -1) -> tuple[int, bytes | None]:
        """Return (version, JSON) of the latest snapshot, or (version, None) if the caller has it."""
        with self._state._lock:
            if self._state._version == since_version or not self._state._snapshot_json:
                return self._state._version, None
            return self._state._version, self._state._snapshot_json

    def history(self, since_step: int = -1) -> list[dict]:
        """Return metrics rows with step greater than `since_step`."""
        with self._state._lock:
            return [row for row in self._state._history if row["step"] > since_step]

    def _status_locked(self) -> dict:
        if self._state._compile_state in ("compiling", "warming") and self._state._compile_started is not None:
            compile_elapsed = round(time.monotonic() - self._state._compile_started, 1)
        else:
            compile_elapsed = 0.0
        return {
            "status": self._state._status,
            "paused": self._state._paused,
            "step": int(self._state._step),
            "tick": int(self._state._tick),
            "epoch": int(self._state._epoch),
            "seed": int(self._state._seed),
            "device": self._state._device,
            "physics_ticks": int(self._state._physics_ticks),
            "compile_state": self._state._compile_state,
            "compile_label": self._state._compile_label,
            "compile_elapsed_s": float(compile_elapsed),
            "compile_count": int(self._state._compile_count),
            "last_step_ms": round(float(self._state._last_step_ms), 1),
            "steps_per_tick": int(self._state._steps_per_tick),
            "max_tps": float(self._state._max_tps),
            "steps_per_sec": round(self._state._sps, 1),
            "error": self._state._error,
            "pass_enabled": [bool(v) for v in self._state._pass_enabled],
            "pass_rates": [int(v) for v in self._state._pass_rates],
            "undo_depth": len(self._state._undo),
            "redo_depth": len(self._state._redo),
            "has_snapshot": self._state._snapshot is not None,
            "preset": self._state._preset,
            "agent_kinds": self._agent_kind_names(),
        }

    def inspect_cell(self, x: int, y: int, z: int) -> dict:
        """Return every field of one cell plus its neighbor reactions (slice 1 `inspect_cell`)."""
        from evolutionary_neural_networks.matter.sandbox import inspect_cell as _inspect_cell

        with self._state._lock:
            cells = self._state._cells
        return _jsonable(_inspect_cell(cells, self._state._chem, int(x), int(y), int(z)))

    def agent_senses(self, slot: int) -> dict:
        """Return the vision mask dict for one agent slot as strict JSON values."""
        from evolutionary_neural_networks.matter.sandbox import agent_vision_mask

        slot = _check_int(slot, 0, self._state._capacity - 1, "slot")
        with self._state._lock:
            cells, bodies = self._state._cells, self._state._bodies
        mask = agent_vision_mask(cells, bodies, self._state._chem, self._state._body_cfg, slot)
        return _jsonable(mask)
