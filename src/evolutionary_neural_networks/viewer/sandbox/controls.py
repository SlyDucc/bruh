"""Applies viewer control commands to the sandbox simulation."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import Bodies, compute_grounded
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.viewer.sandbox.state import _check_int

MAX_PHYSICS_TICKS = 16
MAX_TICKS_PER_COMMAND = 64
MAX_SEED = 2**32 - 1
MIN_MAX_TPS = 0.5
MAX_MAX_TPS = 60.0


def _check_tps(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"max_tps must be a number from {MIN_MAX_TPS} to {MAX_MAX_TPS}")
    number = float(value)
    if not math.isfinite(number) or not MIN_MAX_TPS <= number <= MAX_MAX_TPS:
        raise ValueError(f"max_tps must be a number from {MIN_MAX_TPS} to {MAX_MAX_TPS}")
    return number


_MUTATION_ACTIONS = frozenset(
    {"undo", "redo", "snapshot", "restore", "passes", "preset", "spawn_agent", "remove_agent", "clear_agents"}
)


class SandboxControls:
    """Control dispatch and synchronous world mutations for `SandboxSimulation`."""

    def __init__(self, state):
        self._state = state

    def control(self, cmd: dict) -> dict:
        """Apply one page command. Flag actions queue for the loop; world mutations publish now."""
        action = cmd.get("action")
        if action == "edit":
            return self._control_edit(cmd)
        if action in _MUTATION_ACTIONS:
            return self._control_mutation(cmd, action)
        if action == "reset":
            return self._control_reset(cmd)
        return self._control_flag(cmd, action)

    def _control_flag(self, cmd: dict, action: str) -> dict:
        """Queue one flag action (pause/resume/step/tick/set) for the loop thread."""
        with self._state._wake:
            if action == "pause":
                self._state._paused = True
                if self._state._status not in ("error", "stopped"):
                    self._state._status = "paused"
            elif action == "resume":
                self._state._paused = False
                self._state._pending_steps = 0
                if self._state._status not in ("error", "stopped"):
                    self._state._status = "running" if self._state._compiled else "compiling"
            elif action == "step":
                self._state._paused = True
                self._state._pending_steps += 1
            elif action == "tick":
                self._state._pending_ticks += _check_int(cmd.get("n", 1), 1, MAX_TICKS_PER_COMMAND, "n")
            elif action == "set":
                self._state._apply_set(cmd)
            else:
                raise ValueError(f"unknown action: {action!r}")
            self._state._control_gen += 1
            self._state._wake.notify_all()
            return self._state.view._status_locked()

    def _control_reset(self, cmd: dict) -> dict:
        """Reset the world synchronously under the edit lock and return the fresh status."""
        seed = _check_int(cmd.get("seed", self._state._seed), 0, MAX_SEED, "seed")
        with self._state._edit_lock():
            captured = self._state._reset_locked(seed)
            self._state.publisher._publish_captured(captured)
            with self._state._wake:
                if self._state._status not in ("error", "stopped"):
                    self._state._status = (
                        "paused" if self._state._paused else ("running" if self._state._compiled else "compiling")
                    )
                self._state._control_gen += 1
                self._state._wake.notify_all()
                return self._state.view._status_locked()

    def _control_edit(self, cmd: dict) -> dict:
        edit = cmd.get("edit")
        if not isinstance(edit, dict):
            raise ValueError("edit must be an object")
        from evolutionary_neural_networks.matter.sandbox import apply_edit

        epoch = cmd.get("epoch", edit.get("epoch"))
        clean_edit = {k: v for k, v in edit.items() if k != "epoch"}
        with self._state._edit_lock():
            if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch < self._state._epoch:
                raise ValueError("stale epoch")
            new_cells = apply_edit(self._state._cells, clean_edit, self._state._chem)
            self._state._undo.append(self._state._cells)
            self._state._redo.clear()
            self._state._cells = new_cells
            captured = self._state.publisher._capture_publish(None)
        self._state.publisher._publish_captured(captured)
        with self._state._wake:
            self._state._control_gen += 1
            self._state._wake.notify_all()
            return self._state.view._status_locked()

    def _control_mutation(self, cmd: dict, action: str) -> dict:
        with self._state._edit_lock():
            captured = _MUTATION_HANDLERS[action](self, cmd)
        if captured is not None:
            self._state.publisher._publish_captured(captured)
        with self._state._wake:
            self._state._control_gen += 1
            self._state._wake.notify_all()
            return self._state.view._status_locked()

    @staticmethod
    def _parse_pass_value(value, current: tuple, names: list[str], label: str) -> list:
        def check(item):
            if label == "enabled":
                if not isinstance(item, bool):
                    raise ValueError("enabled entries must be booleans")
                return bool(item)
            return _check_int(item, 1, 2**31 - 1, "rate")

        if isinstance(value, dict):
            out = list(current)
            for name, item in value.items():
                if name not in names:
                    raise ValueError(f"unknown pass: {name!r}")
                out[names.index(name)] = check(item)
            return out
        if isinstance(value, (list, tuple)):
            if len(value) != len(names):
                raise ValueError(f"{label} must have {len(names)} entries aligned with pass_names")
            return [check(item) for item in value]
        raise ValueError(f"{label} must be a list or an object keyed by pass name")

    def _apply_spawn(self, cmd: dict) -> None:
        kind = cmd.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError("spawn_agent needs a kind")
        if kind not in self._state.view._agent_kind_names():
            raise ValueError(f"unknown agent kind: {kind!r}")
        shape = tuple(int(s) for s in np.asarray(self._state._cells.material).shape)
        pos = []
        for axis, label in enumerate(("x", "y", "z")):
            value = _check_int(cmd.get(label), 0, shape[axis] - 1, label)
            pos.append(value)
        facing = _check_int(cmd.get("facing", 0), 0, 3, "facing")
        alive = np.asarray(self._state._bodies.alive, dtype=bool)
        if cmd.get("slot") is not None:
            slot = _check_int(cmd["slot"], 0, self._state._capacity - 1, "slot")
            if alive[slot]:
                raise ValueError(f"agent slot {slot} is occupied")
        else:
            free = np.nonzero(~alive)[0]
            if len(free) == 0:
                raise ValueError("no free agent slot")
            slot = int(free[0])
        brain, params = self._state._make_agent(kind)
        cfg = self._state._body_cfg
        arrays = {
            name: np.array(value)
            for name in Bodies.__dataclass_fields__
            if (value := getattr(self._state._bodies, name)) is not None
        }
        arrays["pos"][slot] = pos
        arrays["facing"][slot] = facing
        arrays["alive"][slot] = True
        arrays["energy"][slot] = cfg.initial_energy
        arrays["health"][slot] = cfg.max_health
        arrays["oxygen"][slot] = 1.0
        arrays["body_temp"][slot] = cfg.initial_temp
        arrays["grounded"][slot] = False
        arrays["inv_mat"][slot] = 0
        arrays["inv_temp"][slot] = 0
        arrays["inv_age"][slot] = 0
        arrays["inv_burn"][slot] = 0
        arrays["inv_has"][slot] = False
        if "signal" in arrays:
            arrays["signal"][slot] = 0
        bodies = self._state._bodies.replace(**{name: jnp.asarray(v, dtype=v.dtype) for name, v in arrays.items()})
        bodies = bodies.replace(grounded=compute_grounded(bodies, self._state._cells, self._state._chem))
        self._state._set_slot(bodies, slot, kind, (brain, params, self._state._new_carry(brain)))

    def _apply_preset(self, cmd: dict) -> None:
        name = cmd.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("preset needs a name")
        seed = _check_int(cmd.get("seed", self._state._seed), 0, MAX_SEED, "seed")
        grid = self._state._grid
        if cmd.get("grid") is not None:
            raw = cmd["grid"]
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError("grid must be [X, Y, Z]")
            grid = Config(*[_check_int(v, 4, 2**31 - 1, "grid size") for v in raw])
        from evolutionary_neural_networks.viewer.sandbox.presets import build_preset_scene

        scene = build_preset_scene(name, grid, self._state._chem, seed=seed, max_agents=self._state._capacity)
        self._state._apply_scene_locked(scene, preset=name)
        self._state._undo.clear()
        self._state._redo.clear()
        self._state._snapshot = None
        with self._state._lock:
            self._state._history.clear()
            self._state._epoch += 1


def _mutate_undo(sim, cmd: dict):
    if not sim._state._undo:
        raise ValueError("nothing to undo")
    sim._state._redo.append(sim._state._cells)
    sim._state._cells = sim._state._undo.pop()
    return sim._state.publisher._capture_publish(None)


def _mutate_redo(sim, cmd: dict):
    if not sim._state._redo:
        raise ValueError("nothing to redo")
    sim._state._undo.append(sim._state._cells)
    sim._state._cells = sim._state._redo.pop()
    return sim._state.publisher._capture_publish(None)


def _mutate_snapshot(sim, cmd: dict):
    sim._state._snapshot = sim._state._make_scene()
    return None


def _mutate_restore(sim, cmd: dict):
    if sim._state._snapshot is None:
        raise ValueError("no snapshot to restore")
    sim._state._apply_scene_locked(sim._state._snapshot)
    return sim._state.publisher._capture_publish(None)


def _mutate_passes(sim, cmd: dict):
    sim._state._apply_passes(cmd)
    return None


def _mutate_preset(sim, cmd: dict):
    sim._apply_preset(cmd)
    return sim._state.publisher._capture_publish(None)


def _mutate_spawn(sim, cmd: dict):
    sim._apply_spawn(cmd)
    return sim._state.publisher._capture_publish(None)


def _mutate_remove(sim, cmd: dict):
    sim._state._apply_remove(cmd)
    return sim._state.publisher._capture_publish(None)


def _mutate_clear_agents(sim, cmd: dict):
    sim._state._apply_clear_agents()
    return sim._state.publisher._capture_publish(None)


_MUTATION_HANDLERS = {
    "undo": _mutate_undo,
    "redo": _mutate_redo,
    "snapshot": _mutate_snapshot,
    "restore": _mutate_restore,
    "passes": _mutate_passes,
    "preset": _mutate_preset,
    "spawn_agent": _mutate_spawn,
    "remove_agent": _mutate_remove,
    "clear_agents": _mutate_clear_agents,
}
