"""Runs a material sandbox world for the viewer (brief 230, slice 3).

`SandboxSimulation` matches the `viewer/matter_sim.py` duck interface
(`info()` / `status()` / `state(v)` / `history(since)` / `control(cmd)` /
`start()` / `stop()`), so `ViewerServer` can serve it untouched, and adds
the sandbox surface: pure world edits through `matter.sandbox.apply_edit`,
undo/redo stacks, a scene snapshot bookmark, pass toggles and rates,
preset loads, agent spawn/remove, cell inspection, agent vision senses,
and `.npz` scene export/import.

Slice 1 (`matter.sandbox`) and slice 2 (`scenarios.sandbox_presets`) are
imported lazily inside methods, so this module imports and the CLI parse
test passes before those slices merge. Construction starts paused with
no brain work: brains are created lazily per agent slot on first spawn
or first step with living agents (the zero-brain fast path).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.bodies import Bodies, BodyConfig, compute_grounded
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.viewer.sandbox_runner import SandboxRunnerMixin
from evolutionary_neural_networks.viewer.sandbox_state import MAX_STEPS_PER_TICK, SandboxStateMixin, _pass_names

DEFAULT_SHAPE = (32, 16, 32)
DEFAULT_PHYSICS_TICKS = 4
MAX_PHYSICS_TICKS = 16
DEFAULT_STEPS_PER_TICK = 1
DEFAULT_MAX_TPS = 10.0
DEFAULT_CAPACITY_FLOOR = 8
MAX_TICKS_PER_COMMAND = 64
MIN_MAX_TPS = 0.5
MAX_MAX_TPS = 30.0
MAX_SEED = 2**32 - 1
CATALOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "matter" / "catalog"


def _check_int(value, lo: int, hi: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer from {lo} to {hi}")
    return int(value)


def _check_tps(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"max_tps must be a number from {MIN_MAX_TPS} to {MAX_MAX_TPS}")
    number = float(value)
    if not math.isfinite(number) or not MIN_MAX_TPS <= number <= MAX_MAX_TPS:
        raise ValueError(f"max_tps must be a number from {MIN_MAX_TPS} to {MAX_MAX_TPS}")
    return number


@dataclass(frozen=True)
class SandboxSimConfig:
    """Fixed facts of one sandbox viewer run: grid size, seed, and preset."""

    size_x: int = DEFAULT_SHAPE[0]
    size_y: int = DEFAULT_SHAPE[1]
    size_z: int = DEFAULT_SHAPE[2]
    num_agents: int = 0
    physics_ticks: int = DEFAULT_PHYSICS_TICKS
    seed: int = 42
    steps_per_tick: int = DEFAULT_STEPS_PER_TICK
    max_tps: float = DEFAULT_MAX_TPS
    catalog_dir: pathlib.Path = CATALOG_DIR
    genome_path: pathlib.Path | None = None
    preset: str | None = "empty"
    warmup: bool = False


def _empty_bodies(count: int, cfg: BodyConfig) -> Bodies:
    """Return `count` dead body slots at the origin (mirror of slice 1 `empty_bodies`)."""
    return Bodies(
        pos=jnp.zeros((count, 3), jnp.int32),
        facing=jnp.zeros((count,), jnp.int32),
        energy=jnp.full((count,), cfg.initial_energy, jnp.float32),
        health=jnp.full((count,), cfg.max_health, jnp.float32),
        body_temp=jnp.full((count,), cfg.initial_temp, jnp.float32),
        grounded=jnp.zeros((count,), jnp.bool_),
        inv_mat=jnp.zeros((count, cfg.inventory_size), jnp.uint8),
        inv_temp=jnp.zeros((count, cfg.inventory_size), jnp.bfloat16),
        inv_age=jnp.zeros((count, cfg.inventory_size), jnp.uint8),
        inv_burn=jnp.zeros((count, cfg.inventory_size), jnp.uint8),
        inv_has=jnp.zeros((count, cfg.inventory_size), jnp.bool_),
        alive=jnp.zeros((count,), jnp.bool_),
    )


def _resize_bodies(bodies: Bodies, count: int) -> Bodies:
    """Pad with dead slots or truncate `bodies` to exactly `count` slots."""
    current = int(np.asarray(bodies.pos).shape[0])
    if current == count:
        return bodies

    def fix(arr):
        values = np.asarray(arr)
        if current < count:
            pad = [(0, count - current)] + [(0, 0)] * (values.ndim - 1)
            values = np.pad(values, pad)
        else:
            values = values[:count]
        return jnp.asarray(values, dtype=values.dtype)

    fields = {
        name: None if getattr(bodies, name) is None else fix(getattr(bodies, name))
        for name in Bodies.__dataclass_fields__
    }
    return Bodies(**fields)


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


class SandboxSimulation(SandboxStateMixin, SandboxRunnerMixin):
    """A material sandbox world stepped by a thread, like `MatterSimulation`.

    Starts paused. World edits, undo/redo, snapshot/restore, preset loads,
    and agent spawn/remove apply synchronously under a step lock and
    publish immediately; `step` and `tick` queue work for the loop thread
    (mirroring `MatterSimulation`). No brain is built in `__init__` when
    no agent is living: brains appear lazily on spawn or first step.
    """

    def __init__(
        self,
        config: SandboxSimConfig,
        *,
        chem: Chemistry | None = None,
        history_len: int = 2000,
    ):
        """Store the config and catalog, build the initial scene. No compile, no thread start."""
        self._config = config
        self._chem = chem if chem is not None else compile_catalog(config.catalog_dir)
        self._empty_mask = np.asarray(self._chem.empty, dtype=bool)
        self._body_cfg = BodyConfig()
        self._loaded_genome = None
        self._loaded_cfg: dict | None = None
        if config.genome_path is not None:
            from evolutionary_neural_networks.scenarios.genome_io import load_genome

            self._loaded_genome, self._loaded_cfg, _meta = load_genome(config.genome_path)
        self._grid = Config(config.size_x, config.size_y, config.size_z)
        self._capacity = max(int(config.num_agents), DEFAULT_CAPACITY_FLOOR)
        self._steps_per_tick = _check_int(config.steps_per_tick, 1, MAX_STEPS_PER_TICK, "steps_per_tick")
        self._max_tps = _check_tps(config.max_tps)
        self._seed = _check_int(config.seed, 0, MAX_SEED, "seed")
        self._physics_ticks = _check_int(config.physics_ticks, 1, MAX_PHYSICS_TICKS, "physics_ticks")
        self._device = "gpu" if jax.default_backend() in ("gpu", "cuda", "rocm") else "cpu"

        self._init_runtime_fields(history_len)
        self._build_initial_scene()

    def _init_runtime_fields(self, history_len: int) -> None:
        """Initialise locks, counters, and world state containers (called from `__init__`)."""
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._step_lock = threading.Lock()
        self._paused = True
        self._reset_seed: int | None = None
        self._pending_steps = 0
        self._pending_ticks = 0
        self._stop = False
        self._status = "starting"
        self._error: str | None = None
        self._step = 0
        self._tick = 0
        self._epoch = 0
        self._control_gen = 0
        self._sps = 0.0
        self._version = 0
        self._snapshot_json = b""
        self._history: deque[dict] = deque(maxlen=history_len)
        self._undo: deque[Cells] = deque(maxlen=32)
        self._redo: deque[Cells] = deque(maxlen=32)
        self._snapshot = None
        self._brains: dict[int, tuple] = {}
        self._kinds: list[str | None] = [None] * self._capacity
        self._rng_key = jax.random.PRNGKey(self._seed)
        self._last_reward = jnp.zeros((self._capacity,), jnp.float32)
        self._pass_enabled: tuple[bool, ...] = (True,) * len(DEFAULT_PASS_RATES)
        self._pass_rates: tuple[int, ...] = tuple(DEFAULT_PASS_RATES)
        self._preset: str | None = None
        self._phys_fns: dict = {}
        self._agent_fns: tuple | None = None
        self._brain_fns: dict = {}
        self._brain_vmap_fns: dict = {}
        self._brain_vmap_bad: set = set()
        self._fn_lock = threading.Lock()
        self._edits_waiting = 0
        self._compiled = False
        self._scene_gen = 0
        self._pub_seq = 0
        self._pub_published_seq = 0
        self._compile_count = 0
        self._compile_state = "idle"
        self._compile_label = ""
        self._compile_started: float | None = None
        self._last_step_ms = 0.0

    def _build_initial_scene(self) -> None:
        """Build the preset or empty initial scene and the sim thread handle (called from `__init__`)."""
        if self._config.preset is not None:
            from evolutionary_neural_networks.scenarios.sandbox_presets import build_preset_scene

            scene = build_preset_scene(
                self._config.preset, self._grid, self._chem, seed=self._seed, max_agents=self._capacity
            )
            self._apply_scene_locked(scene)
        else:
            self._cells = initial_cells(self._grid, self._chem)
            self._bodies = _empty_bodies(self._capacity, self._body_cfg)

        self._thread = threading.Thread(target=self._loop, name="sandbox-sim", daemon=True)
        self._warmup_thread: threading.Thread | None = None
        self._want_warmup = bool(self._config.warmup)

    def start(self) -> None:
        """Start warmup (if configured) and the background simulation thread.

        Warmup starts here, not in `__init__`, so a caller can import a scene
        first and the background compile dry-runs the imported world.
        """
        if self._want_warmup and self._warmup_thread is None:
            self._warmup_thread = threading.Thread(target=self._warmup_run, name="sandbox-warmup", daemon=True)
            self._warmup_thread.start()
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Ask the threads to stop and wait up to `timeout` seconds in total for them."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._wake:
            self._stop = True
            self._wake.notify_all()
        self._thread.join(timeout)
        if self._warmup_thread is not None:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            self._warmup_thread.join(remaining)

    # ----- control (any thread) -----

    def control(self, cmd: dict) -> dict:
        """Apply one page command. Flag actions queue for the loop; world mutations publish now."""
        action = cmd.get("action")
        if action == "edit":
            return self._control_edit(cmd)
        if action in (
            "undo",
            "redo",
            "snapshot",
            "restore",
            "passes",
            "preset",
            "spawn_agent",
            "remove_agent",
            "clear_agents",
        ):
            return self._control_mutation(cmd, action)
        if action == "reset":
            return self._control_reset(cmd)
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
                steps = (
                    _check_int(cmd["steps_per_tick"], 1, MAX_STEPS_PER_TICK, "steps_per_tick")
                    if "steps_per_tick" in cmd
                    else None
                )
                tps = _check_tps(cmd["max_tps"]) if "max_tps" in cmd else None
                ticks = (
                    _check_int(cmd["physics_ticks"], 1, MAX_PHYSICS_TICKS, "physics_ticks")
                    if "physics_ticks" in cmd
                    else None
                )
                if steps is None and tps is None and ticks is None:
                    raise ValueError("set needs steps_per_tick and/or max_tps and/or physics_ticks")
                if steps is not None:
                    self._steps_per_tick = steps
                if tps is not None:
                    self._max_tps = tps
                if ticks is not None:
                    self._physics_ticks = ticks
            else:
                raise ValueError(f"unknown action: {action!r}")
            self._control_gen += 1
            self._wake.notify_all()
            return self._status_locked()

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

    @contextlib.contextmanager
    def _edit_lock(self):
        """Hold the step lock for a page edit; the loop yields to waiting edits between steps."""
        with self._lock:
            self._edits_waiting += 1
        try:
            self._step_lock.acquire()
        finally:
            with self._wake:
                self._edits_waiting -= 1
                self._wake.notify_all()
        try:
            yield
        finally:
            self._step_lock.release()

    def _yield_to_edits(self) -> None:
        """Let page edits that wait for the step lock go first, so a running world stays editable."""
        with self._wake:
            while self._edits_waiting and not self._stop:
                self._wake.wait(0.05)

    def _yield_step_lock(self) -> None:
        """Release the step lock, let waiting edits run, then reacquire it. Caller holds it on entry."""
        self._step_lock.release()
        try:
            self._yield_to_edits()
        finally:
            self._step_lock.acquire()

    def _control_mutation(self, cmd: dict, action: str) -> dict:
        captured = None
        with self._edit_lock():
            if action == "undo":
                if not self._undo:
                    raise ValueError("nothing to undo")
                self._redo.append(self._cells)
                self._cells = self._undo.pop()
                captured = self._capture_publish(None)
            elif action == "redo":
                if not self._redo:
                    raise ValueError("nothing to redo")
                self._undo.append(self._cells)
                self._cells = self._redo.pop()
                captured = self._capture_publish(None)
            elif action == "snapshot":
                self._snapshot = self._make_scene()
            elif action == "restore":
                if self._snapshot is None:
                    raise ValueError("no snapshot to restore")
                self._apply_scene_locked(self._snapshot)
                captured = self._capture_publish(None)
            elif action == "passes":
                self._apply_passes(cmd)
            elif action == "preset":
                self._apply_preset(cmd)
                captured = self._capture_publish(None)
            elif action == "spawn_agent":
                self._apply_spawn(cmd)
                captured = self._capture_publish(None)
            elif action == "remove_agent":
                self._apply_remove(cmd)
                captured = self._capture_publish(None)
            elif action == "clear_agents":
                self._apply_clear_agents()
                captured = self._capture_publish(None)
        if captured is not None:
            self._publish_captured(captured)
        with self._wake:
            self._control_gen += 1
            self._wake.notify_all()
            return self._status_locked()

    def _apply_passes(self, cmd: dict) -> None:
        names = _pass_names()
        if "enabled" in cmd and cmd["enabled"] is not None:
            self._pass_enabled = tuple(self._parse_pass_value(cmd["enabled"], self._pass_enabled, names, "enabled"))
        if "rates" in cmd and cmd["rates"] is not None:
            self._pass_rates = tuple(self._parse_pass_value(cmd["rates"], self._pass_rates, names, "rates"))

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
        from evolutionary_neural_networks.scenarios.sandbox_presets import build_preset_scene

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
        self._kinds[slot] = kind
        self._brains[slot] = (brain, params, carry)

    def _apply_remove(self, cmd: dict) -> None:
        slot = _check_int(cmd.get("slot"), 0, self._capacity - 1, "slot")
        alive = np.array(self._bodies.alive, dtype=bool)
        alive[slot] = False
        self._bodies = self._bodies.replace(alive=jnp.asarray(alive))
        self._kinds[slot] = None
        self._brains.pop(slot, None)

    def _apply_clear_agents(self) -> None:
        alive = np.zeros((self._capacity,), dtype=bool)
        self._bodies = self._bodies.replace(alive=jnp.asarray(alive))
        self._kinds = [None] * self._capacity
        self._brains.clear()

    # ----- sandbox reads -----

    def inspect_cell(self, x: int, y: int, z: int) -> dict:
        """Return every field of one cell plus its neighbor reactions (slice 1 `inspect_cell`)."""
        from evolutionary_neural_networks.matter.sandbox import inspect_cell as _inspect_cell

        with self._lock:
            cells = self._cells
        return _jsonable(_inspect_cell(cells, self._chem, int(x), int(y), int(z)))

    def agent_senses(self, slot: int) -> dict:
        """Return the vision mask dict for one agent slot as strict JSON values."""
        from evolutionary_neural_networks.matter.sandbox import agent_vision_mask

        slot = _check_int(slot, 0, self._capacity - 1, "slot")
        with self._lock:
            cells, bodies = self._cells, self._bodies
        mask = agent_vision_mask(cells, bodies, self._chem, self._body_cfg, slot)
        return _jsonable(mask)

    def export_scene_bytes(self) -> bytes:
        """Serialize the current scene to `.npz` bytes (slice 1 `save_scene`)."""
        from evolutionary_neural_networks.matter.sandbox import save_scene

        with self._lock:
            scene = self._make_scene()
        buf = io.BytesIO()
        save_scene(buf, scene, self._chem)
        return buf.getvalue()

    def import_scene_bytes(self, raw: bytes) -> None:
        """Replace the current world with a `.npz` scene from `load_scene` and publish it."""
        from evolutionary_neural_networks.matter.sandbox import load_scene

        scene = load_scene(io.BytesIO(bytes(raw)), self._chem)
        with self._edit_lock():
            self._apply_scene_locked(scene)
            self._undo.clear()
            self._redo.clear()
            self._snapshot = None
            with self._lock:
                self._history.clear()
                self._epoch += 1
            captured = self._capture_publish(None)
        self._publish_captured(captured)
        with self._wake:
            self._wake.notify_all()

    def _make_scene(self):
        from evolutionary_neural_networks.matter.sandbox import Scene

        return Scene(
            cells=self._cells,
            bodies=self._bodies,
            seed=int(self._seed),
            tick=int(self._tick),
            step=int(self._step),
            pass_enabled=tuple(bool(v) for v in self._pass_enabled),
            pass_rates=tuple(int(v) for v in self._pass_rates),
            agent_kinds=tuple(kind or "" for kind in self._kinds),
            physics_ticks=int(self._physics_ticks),
            rng_key=self._rng_key,
            preset=self._preset,
        )

    def _apply_scene_locked(self, scene, preset: str | None = None) -> None:
        """Adopt a slice 1 `Scene` as the current world. Call with the step lock held (or in `__init__`)."""
        self._cells = scene.cells
        self._bodies = _resize_bodies(scene.bodies, self._capacity)
        self._seed = int(scene.seed)
        self._tick = int(scene.tick)
        self._step = int(scene.step)
        enabled = [bool(v) for v in (scene.pass_enabled or ())]
        rates = [int(v) for v in (scene.pass_rates or ())]
        size = len(self._pass_enabled)
        self._pass_enabled = tuple((enabled + [True] * size)[:size])
        self._pass_rates = tuple((rates + [1] * size)[:size])
        if scene.physics_ticks and 1 <= int(scene.physics_ticks) <= MAX_PHYSICS_TICKS:
            self._physics_ticks = int(scene.physics_ticks)
        self._scene_gen += 1
        self._rng_key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(self._seed)
        kinds = [kind or None for kind in (scene.agent_kinds or ())]
        self._kinds = (kinds + [None] * self._capacity)[: self._capacity]
        self._preset = preset if preset is not None else scene.preset
        self._brains.clear()
        self._last_reward = jnp.zeros((self._capacity,), jnp.float32)

    # ----- stepping -----

    def reset_state(self, seed: int | None = None) -> None:
        """Build a fresh world from `seed` (default: the current seed) and publish it synchronously."""
        seed = _check_int(self._seed if seed is None else seed, 0, MAX_SEED, "seed")
        with self._edit_lock():
            captured = self._reset_locked(seed)
            self._publish_captured(captured)
        with self._wake:
            self._control_gen += 1
            self._wake.notify_all()

    def _reset_locked(self, seed: int):
        """Reset the world under the step lock and capture its host publish. Returns the capture."""
        if self._preset is not None:
            from evolutionary_neural_networks.scenarios.sandbox_presets import build_preset_scene

            grid = Config(*[int(s) for s in np.asarray(self._cells.material).shape])
            scene = build_preset_scene(self._preset, grid, self._chem, seed=seed, max_agents=self._capacity)
            self._apply_scene_locked(scene)
        else:
            self._cells = initial_cells(self._grid, self._chem)
            self._bodies = _empty_bodies(self._capacity, self._body_cfg)
            self._seed = seed
            self._tick = 0
            self._step = 0
            self._rng_key = jax.random.PRNGKey(seed)
            self._brains.clear()
            self._scene_gen += 1
        self._undo.clear()
        self._redo.clear()
        self._snapshot = None
        with self._lock:
            self._history.clear()
            self._epoch += 1
        return self._capture_publish(None, from_host=True)

    def _capture_publish(self, metrics: dict | None, *, from_host: bool = False):
        """Snapshot the publish inputs under the step lock and stamp them with the next sequence and epoch."""
        with self._lock:
            self._pub_seq += 1
            seq = self._pub_seq
            epoch = int(self._epoch)
        return (seq, int(self._step), int(self._tick), self._cells, self._bodies, metrics, from_host, epoch)

    def _append_history_row(self, row: dict) -> None:
        """Append one metrics row in step order. Caller holds `_lock` and has deduped by step."""
        if not self._history or row["step"] >= self._history[-1]["step"]:
            self._history.append(row)
            return
        rows = sorted([*self._history, row], key=lambda item: item["step"])
        self._history.clear()
        self._history.extend(rows)

    def _publish_captured(self, captured) -> None:
        """Encode one captured state outside the step lock and store it unless a newer publish landed.

        One batched `device_get` pulls every field the snapshot needs (plus
        metrics); the monotonic sequence guard under `_lock` stops an older
        loop-step encode from overwriting a newer edit or reset snapshot.
        A stale same-epoch capture still contributes its metrics row (deduped
        by step), so a superseding edit publish cannot lose a step's history.
        Host captures (reset) skip the device copy entirely.
        """
        seq, step, tick, cells, bodies, metrics, from_host, epoch = captured
        if from_host:
            host_cells, host_bodies, host_metrics = cells, bodies, metrics
        else:
            device_metrics = metrics is not None and any(isinstance(v, jax.Array) for v in metrics.values())
            if device_metrics:
                material, temp, light, odor, sound, host_bodies, m_alive, m_energy, m_health = jax.device_get(
                    (
                        cells.material,
                        cells.temp,
                        cells.light,
                        cells.odor,
                        cells.sound,
                        bodies,
                        metrics["alive_count"],
                        metrics["energy_mean"],
                        metrics["health_mean"],
                    )
                )
                host_metrics = {"alive_count": m_alive, "energy_mean": m_energy, "health_mean": m_health}
            else:
                material, temp, light, odor, sound, host_bodies = jax.device_get(
                    (cells.material, cells.temp, cells.light, cells.odor, cells.sound, bodies)
                )
                host_metrics = metrics
            # `encode_host_snapshot` reads only material and the overlay fields.
            host_cells = Cells(
                material=material,
                temp=temp,
                charge=cells.charge,
                burn=cells.burn,
                age=cells.age,
                light=light,
                odor=odor,
                sound=sound,
            )
        payload = render.encode_host_snapshot(step, tick, host_cells, host_bodies, self._empty_mask)
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        row = render.metrics_row(payload["step"], payload["tick"], host_metrics) if host_metrics is not None else None
        with self._lock:
            if row is not None and epoch == self._epoch and all(r["step"] != row["step"] for r in self._history):
                self._append_history_row(row)
            if seq < self._pub_published_seq:
                return
            self._pub_published_seq = seq
            self._snapshot_json = data
            self._version += 1

    def _publish(self, metrics: dict | None) -> None:
        """Encode the current cells and bodies as the latest viewer snapshot (compatibility shim)."""
        self._publish_captured(self._capture_publish(metrics))

    def _loop(self) -> None:
        try:
            with self._lock:
                self._status = "initializing"
            self.reset_state(self._seed)
            while True:
                with self._wake:
                    while (
                        not self._stop
                        and self._reset_seed is None
                        and self._paused
                        and self._pending_steps == 0
                        and self._pending_ticks == 0
                    ):
                        self._status = "paused"
                        self._wake.wait()
                    if self._stop:
                        self._status = "stopped"
                        return
                    seed, self._reset_seed = self._reset_seed, None
                    gen = self._control_gen
                    ticks = 0
                    steps = 0
                    if seed is None and self._pending_ticks > 0:
                        ticks = self._pending_ticks
                        self._pending_ticks = 0
                    elif seed is None and self._paused and self._pending_steps > 0:
                        self._pending_steps -= 1
                        steps = 1
                    elif seed is None and not self._paused:
                        steps = self._steps_per_tick
                    self._status = "running" if self._compiled else "compiling"
                if seed is not None:
                    self.reset_state(seed)
                    continue
                started = time.perf_counter()
                if ticks:
                    self._physics_once(ticks)
                else:
                    for _ in range(steps):
                        self._yield_to_edits()
                        self.step_once()
                        with self._lock:
                            if self._control_gen != gen or self._stop:
                                break
                elapsed = time.perf_counter() - started
                if not self._paused and self._max_tps > 0 and elapsed < 1.0 / self._max_tps:
                    with self._wake:
                        self._wake.wait(1.0 / self._max_tps - elapsed)
        except Exception:
            with self._lock:
                self._status = "error"
                self._error = traceback.format_exc(limit=5)
            raise
