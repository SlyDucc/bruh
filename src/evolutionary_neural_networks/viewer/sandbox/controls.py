"""Applies page commands and scene files to the sandbox simulation."""

from __future__ import annotations

import io
import threading

from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.viewer.limits import MAX_SEED, MAX_STEPS_PER_TICK, check_int, check_tps
from evolutionary_neural_networks.viewer.sandbox.publish import Capture, SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.run_control import RunControl
from evolutionary_neural_networks.viewer.sandbox.scene_io import load_scene, save_scene
from evolutionary_neural_networks.viewer.sandbox.settings import MAX_PHYSICS_TICKS
from evolutionary_neural_networks.viewer.sandbox.state import SandboxState
from evolutionary_neural_networks.viewer.sandbox.step_gate import StepGate
from evolutionary_neural_networks.viewer.sandbox.view import SandboxView

MAX_TICKS_PER_COMMAND = 64


class SandboxControls:
    """Check each page command, then apply it: run flags wait for the loop, world changes publish now."""

    def __init__(
        self,
        state: SandboxState,
        gate: StepGate,
        run: RunControl,
        publisher: SandboxPublisher,
        view: SandboxView,
        guard: threading.Condition,
        *,
        fluid_flow: bool | None = None,
    ):
        self._state = state
        self._gate = gate
        self._run = run
        self._publisher = publisher
        self._view = view
        self._guard = guard
        self._fluid_flow = fluid_flow  # The solver that opened scene files must use. None keeps the saved one.
        self._flags = {
            "pause": lambda cmd: run.pause(),
            "resume": lambda cmd: run.resume(),
            "step": lambda cmd: run.request_step(),
            "tick": lambda cmd: run.request_ticks(check_int(cmd.get("n", 1), 1, MAX_TICKS_PER_COMMAND, "n")),
        }
        self._mutations = {
            "edit": self._apply_edit,
            "undo": lambda cmd: state.undo(),
            "redo": lambda cmd: state.redo(),
            "restore": self._apply_restore,
            "preset": self._apply_preset,
            "spawn_agent": self._apply_spawn,
            "remove_agent": lambda cmd: state.remove_agent(cmd.get("slot")),
            "clear_agents": lambda cmd: state.clear_agents(),
        }

    def control(self, cmd: dict) -> dict:
        """Apply one page command and return the new status."""
        action = cmd.get("action")
        if action in self._mutations:
            with self._gate.edit():
                self._mutations[action](cmd)
                captured = self._publisher.capture()
            self._publisher.publish(captured)
        elif action == "passes":
            with self._gate.edit():
                self._state.set_passes(cmd.get("enabled"), cmd.get("rates"))
        elif action == "snapshot":
            with self._gate.boundary():
                self._state.save_snapshot()
        elif action == "set":
            self._apply_set(cmd)
        elif action == "reset":
            return self._control_reset(cmd)
        elif action not in self._flags:
            raise ValueError(f"unknown action: {action!r}")
        with self._guard:
            if action in self._flags:
                self._flags[action](cmd)
            return self._changed_status()

    def _changed_status(self) -> dict:
        self._run.notify_change()
        return self._view.status()

    def _control_reset(self, cmd: dict) -> dict:
        """Reset the world and return the fresh status before the loop can step it."""
        seed = check_int(cmd.get("seed", self._state.seed), 0, MAX_SEED, "seed")
        with self._gate.edit():
            self._publisher.publish(self._reset_world(seed))
            with self._guard:
                self._run.refresh_status()
                return self._changed_status()

    def reset_state(self, seed: int | None = None) -> None:
        """Build a fresh world from `seed` (default: the current seed) and publish it synchronously."""
        seed = check_int(self._state.seed if seed is None else seed, 0, MAX_SEED, "seed")
        with self._gate.edit():
            self._publisher.publish(self._reset_world(seed))
        self._run.notify_change()

    def _reset_world(self, seed: int) -> Capture:
        self._state.reset(seed)
        self._publisher.start_epoch()
        return self._publisher.capture()

    def _apply_set(self, cmd: dict) -> None:
        """Check all fields before any change."""
        steps = tps = ticks = None
        if "steps_per_tick" in cmd:
            steps = check_int(cmd["steps_per_tick"], 1, MAX_STEPS_PER_TICK, "steps_per_tick")
        if "max_tps" in cmd:
            tps = check_tps(cmd["max_tps"])
        if "physics_ticks" in cmd:
            ticks = check_int(cmd["physics_ticks"], 1, MAX_PHYSICS_TICKS, "physics_ticks")
        if steps is None and tps is None and ticks is None:
            raise ValueError("set needs steps_per_tick and/or max_tps and/or physics_ticks")
        if ticks is not None:
            # An edit can enter a step that has read its tick count but not its rates, and mix the two.
            with self._gate.boundary():
                self._state.set_physics_ticks(ticks)
        self._run.set_speed(steps, tps)

    def _apply_edit(self, cmd: dict) -> None:
        edit = cmd.get("edit")
        if not isinstance(edit, dict):
            raise ValueError("edit must be an object")
        epoch = cmd.get("epoch", edit.get("epoch"))
        stroke = edit.get("stroke")
        if stroke is not None and not (isinstance(stroke, str) and 0 < len(stroke) <= 64):
            raise ValueError("stroke must be a string of 1 to 64 characters")
        if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch < self._publisher.epoch:
            raise ValueError("stale epoch")
        self._state.edit_cells({k: v for k, v in edit.items() if k not in ("epoch", "stroke")}, stroke)

    def _apply_restore(self, cmd: dict) -> None:
        self._state.restore_snapshot()
        self._publisher.start_epoch(keep_until_step=self._state.step)

    def _apply_preset(self, cmd: dict) -> None:
        name = cmd.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("preset needs a name")
        seed = check_int(cmd.get("seed", self._state.seed), 0, MAX_SEED, "seed")
        grid = self._state.grid
        if cmd.get("grid") is not None:
            raw = cmd["grid"]
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError("grid must be [X, Y, Z]")
            grid = Config(*[check_int(v, 4, 2**31 - 1, "grid size") for v in raw])
        self._state.load_preset(name, grid, seed)
        self._publisher.start_epoch()

    def _apply_spawn(self, cmd: dict) -> None:
        kind = cmd.get("kind")
        if not isinstance(kind, str) or not kind:
            raise ValueError("spawn_agent needs a kind")
        if kind not in self._state.agent_kinds():
            raise ValueError(f"unknown agent kind: {kind!r}")
        x, y, z = (
            check_int(cmd.get(label), 0, size - 1, label) for label, size in zip("xyz", self._state.shape, strict=True)
        )
        facing = check_int(cmd.get("facing", 0), 0, 3, "facing")
        self._state.spawn_agent(kind, (x, y, z), facing, cmd.get("slot"))

    # ----- scene files -----

    def export_scene_bytes(self) -> bytes:
        """Serialize the current scene to `.npz` bytes."""
        with self._gate.boundary():
            scene = self._state.scene()
        buf = io.BytesIO()
        save_scene(buf, scene, self._state.chem)
        return buf.getvalue()

    def import_scene_bytes(self, raw: bytes) -> None:
        """Replace the current world with a `.npz` scene and publish it."""
        scene = load_scene(io.BytesIO(bytes(raw)), self._state.chem, fluid_flow=self._fluid_flow)
        with self._gate.edit():
            self._state.import_scene(scene)
            self._publisher.start_epoch()
            captured = self._publisher.capture()
        self._publisher.publish(captured)
        with self._guard:
            self._guard.notify_all()
