"""Applies viewer control commands to the sandbox simulation."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import Bodies, compute_grounded
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.viewer.sandbox.state import MAX_STEPS_PER_TICK, _check_int, _pass_names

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


class SandboxControlsMixin:
    """Control dispatch and synchronous world mutations for `SandboxSimulation`."""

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
        with self._wake:
            if action == "pause":
                self._paused = True
                if self._status not in ("error", "stopped"):
                    self._status = "paused"
            elif action == "resume":
                self._paused = False
                self._pending_steps = 0
                if self._status not in ("error", "stopped"):
                    self._status = "running" if self._compiled else "compiling"
            elif action == "step":
                self._paused = True
                self._pending_steps += 1
            elif action == "tick":
                self._pending_ticks += _check_int(cmd.get("n", 1), 1, MAX_TICKS_PER_COMMAND, "n")
            elif action == "set":
                self._apply_set(cmd)
            else:
                raise ValueError(f"unknown action: {action!r}")
            self._control_gen += 1
            self._wake.notify_all()
            return self._status_locked()

    def _apply_set(self, cmd: dict) -> None:
        """Validate and store the `set` command fields. Caller holds `_wake`."""
        steps = (
            _check_int(cmd["steps_per_tick"], 1, MAX_STEPS_PER_TICK, "steps_per_tick")
            if "steps_per_tick" in cmd
            else None
        )
        tps = _check_tps(cmd["max_tps"]) if "max_tps" in cmd else None
        ticks = (
            _check_int(cmd["physics_ticks"], 1, MAX_PHYSICS_TICKS, "physics_ticks") if "physics_ticks" in cmd else None
        )
        if steps is None and tps is None and ticks is None:
            raise ValueError("set needs steps_per_tick and/or max_tps and/or physics_ticks")
        if steps is not None:
            self._steps_per_tick = steps
        if tps is not None:
            self._max_tps = tps
        if ticks is not None:
            self._physics_ticks = ticks

    def _control_reset(self, cmd: dict) -> dict:
        """Reset the world synchronously under the edit lock and return the fresh status."""
        seed = _check_int(cmd.get("seed", self._seed), 0, MAX_SEED, "seed")
        with self._edit_lock():
            captured = self._reset_locked(seed)
            self._publish_captured(captured)
            with self._wake:
                if self._status not in ("error", "stopped"):
                    self._status = "paused" if self._paused else ("running" if self._compiled else "compiling")
                self._control_gen += 1
                self._wake.notify_all()
                return self._status_locked()

    def _control_edit(self, cmd: dict) -> dict:
        edit = cmd.get("edit")
        if not isinstance(edit, dict):
            raise ValueError("edit must be an object")
        from evolutionary_neural_networks.matter.sandbox import apply_edit

        epoch = cmd.get("epoch", edit.get("epoch"))
        clean_edit = {k: v for k, v in edit.items() if k != "epoch"}
        with self._edit_lock():
            if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch < self._epoch:
                raise ValueError("stale epoch")
            new_cells = apply_edit(self._cells, clean_edit, self._chem)
            self._undo.append(self._cells)
            self._redo.clear()
            self._cells = new_cells
            captured = self._capture_publish(None)
        self._publish_captured(captured)
        with self._wake:
            self._control_gen += 1
            self._wake.notify_all()
            return self._status_locked()

    def _control_mutation(self, cmd: dict, action: str) -> dict:
        with self._edit_lock():
            captured = _MUTATION_HANDLERS[action](self, cmd)
        if captured is not None:
            self._publish_captured(captured)
        with self._wake:
            self._control_gen += 1
            self._wake.notify_all()
            return self._status_locked()

    def _apply_passes(self, cmd: dict) -> None:
        names = _pass_names()
        enabled, rates = self._pass_enabled, self._pass_rates
        if "enabled" in cmd and cmd["enabled"] is not None:
            enabled = tuple(self._parse_pass_value(cmd["enabled"], enabled, names, "enabled"))
        if "rates" in cmd and cmd["rates"] is not None:
            rates = tuple(self._parse_pass_value(cmd["rates"], rates, names, "rates"))
        self._pass_enabled, self._pass_rates = enabled, rates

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

    def _apply_preset(self, cmd: dict) -> None:
        name = cmd.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("preset needs a name")
        seed = _check_int(cmd.get("seed", self._seed), 0, MAX_SEED, "seed")
        grid = self._grid
        if cmd.get("grid") is not None:
            raw = cmd["grid"]
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError("grid must be [X, Y, Z]")
            grid = Config(*[_check_int(v, 4, 2**31 - 1, "grid size") for v in raw])
        from evolutionary_neural_networks.viewer.sandbox.presets import build_preset_scene

        scene = build_preset_scene(name, grid, self._chem, seed=seed, max_agents=self._capacity)
        self._apply_scene_locked(scene, preset=name)
        self._undo.clear()
        self._redo.clear()
        self._snapshot = None
        with self._lock:
            self._history.clear()
            self._epoch += 1

    def _apply_spawn(self, cmd: dict) -> None:
        kind = cmd.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError("spawn_agent needs a kind")
        if kind not in self._agent_kind_names():
            raise ValueError(f"unknown agent kind: {kind!r}")
        shape = tuple(int(s) for s in np.asarray(self._cells.material).shape)
        pos = []
        for axis, label in enumerate(("x", "y", "z")):
            value = _check_int(cmd.get(label), 0, shape[axis] - 1, label)
            pos.append(value)
        facing = _check_int(cmd.get("facing", 0), 0, 3, "facing")
        alive = np.asarray(self._bodies.alive, dtype=bool)
        if cmd.get("slot") is not None:
            slot = _check_int(cmd["slot"], 0, self._capacity - 1, "slot")
            if alive[slot]:
                raise ValueError(f"agent slot {slot} is occupied")
        else:
            free = np.nonzero(~alive)[0]
            if len(free) == 0:
                raise ValueError("no free agent slot")
            slot = int(free[0])
        brain, params = self._make_agent(kind)
        carry = self._new_carry(brain)
        cfg = self._body_cfg
        arrays = {
            name: np.array(value)
            for name in Bodies.__dataclass_fields__
            if (value := getattr(self._bodies, name)) is not None
        }
        arrays["pos"][slot] = pos
        arrays["facing"][slot] = facing
        arrays["alive"][slot] = True
        arrays["energy"][slot] = cfg.initial_energy
        arrays["health"][slot] = cfg.max_health
        arrays["body_temp"][slot] = cfg.initial_temp
        arrays["grounded"][slot] = False
        arrays["inv_mat"][slot] = 0
        arrays["inv_temp"][slot] = 0
        arrays["inv_age"][slot] = 0
        arrays["inv_burn"][slot] = 0
        arrays["inv_has"][slot] = False
        if "signal" in arrays:
            arrays["signal"][slot] = 0
        bodies = self._bodies.replace(**{name: jnp.asarray(v, dtype=v.dtype) for name, v in arrays.items()})
        self._bodies = bodies.replace(grounded=compute_grounded(bodies, self._cells, self._chem))
        self._set_slot(slot, kind, (brain, params, carry))

    def _set_slot(self, slot: int, kind: str | None, entry: tuple | None) -> None:
        """Start a fresh reward history whenever a slot changes occupants."""
        self._last_reward = self._last_reward.at[slot].set(0)
        self._kinds[slot] = kind
        if entry is None:
            self._brains.pop(slot, None)
        else:
            self._brains[slot] = entry

    def _apply_remove(self, cmd: dict) -> None:
        slot = _check_int(cmd.get("slot"), 0, self._capacity - 1, "slot")
        alive = np.array(self._bodies.alive, dtype=bool)
        alive[slot] = False
        self._bodies = self._bodies.replace(alive=jnp.asarray(alive))
        self._set_slot(slot, None, None)

    def _apply_clear_agents(self) -> None:
        alive = np.zeros((self._capacity,), dtype=bool)
        self._bodies = self._bodies.replace(alive=jnp.asarray(alive))
        self._reset_slots()


def _mutate_undo(sim, cmd: dict):
    if not sim._undo:
        raise ValueError("nothing to undo")
    sim._redo.append(sim._cells)
    sim._cells = sim._undo.pop()
    return sim._capture_publish(None)


def _mutate_redo(sim, cmd: dict):
    if not sim._redo:
        raise ValueError("nothing to redo")
    sim._undo.append(sim._cells)
    sim._cells = sim._redo.pop()
    return sim._capture_publish(None)


def _mutate_snapshot(sim, cmd: dict):
    sim._snapshot = sim._make_scene()
    return None


def _mutate_restore(sim, cmd: dict):
    if sim._snapshot is None:
        raise ValueError("no snapshot to restore")
    sim._apply_scene_locked(sim._snapshot)
    return sim._capture_publish(None)


def _mutate_passes(sim, cmd: dict):
    sim._apply_passes(cmd)
    return None


def _mutate_preset(sim, cmd: dict):
    sim._apply_preset(cmd)
    return sim._capture_publish(None)


def _mutate_spawn(sim, cmd: dict):
    sim._apply_spawn(cmd)
    return sim._capture_publish(None)


def _mutate_remove(sim, cmd: dict):
    sim._apply_remove(cmd)
    return sim._capture_publish(None)


def _mutate_clear_agents(sim, cmd: dict):
    sim._apply_clear_agents()
    return sim._capture_publish(None)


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
