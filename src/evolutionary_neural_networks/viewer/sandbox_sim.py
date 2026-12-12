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

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.actions import apply_actions
from evolutionary_neural_networks.matter.bodies import (
    Bodies,
    BodyConfig,
    apply_body_effects,
    compute_grounded,
    resolve_burial,
)
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick

DEFAULT_SHAPE = (32, 16, 32)
DEFAULT_PHYSICS_TICKS = 4
MAX_PHYSICS_TICKS = 16
DEFAULT_STEPS_PER_TICK = 1
DEFAULT_MAX_TPS = 10.0
DEFAULT_CAPACITY_FLOOR = 8
MAX_STEPS_PER_TICK = 64
MAX_TICKS_PER_COMMAND = 64
MIN_MAX_TPS = 0.5
MAX_MAX_TPS = 30.0
MAX_SEED = 2**32 - 1
CATALOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "matter" / "catalog"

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


def _pass_names() -> list[str]:
    try:
        from evolutionary_neural_networks.matter.sandbox import PASS_NAMES

        return list(PASS_NAMES)
    except (ImportError, AttributeError):
        return list(_FALLBACK_PASS_NAMES)


def _preset_names() -> list[str]:
    try:
        from evolutionary_neural_networks.scenarios.sandbox_presets import PRESET_NAMES

        return list(PRESET_NAMES)
    except (ImportError, AttributeError):
        return list(_FALLBACK_PRESETS)


def _registry_agent_kinds() -> list[str]:
    try:
        from evolutionary_neural_networks.scenarios.sandbox_presets import AGENT_KINDS

        return list(AGENT_KINDS)
    except (ImportError, AttributeError):
        return list(_FALLBACK_AGENT_KINDS)


class SandboxSimulation:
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

        if config.preset is not None:
            from evolutionary_neural_networks.scenarios.sandbox_presets import build_preset_scene

            scene = build_preset_scene(
                config.preset, self._grid, self._chem, seed=self._seed, max_agents=self._capacity
            )
            self._apply_scene_locked(scene)
        else:
            self._cells = initial_cells(self._grid, self._chem)
            self._bodies = _empty_bodies(self._capacity, self._body_cfg)

        self._thread = threading.Thread(target=self._loop, name="sandbox-sim", daemon=True)
        self._warmup_thread: threading.Thread | None = None
        if config.warmup:
            self._warmup_thread = threading.Thread(target=self._warmup_run, name="sandbox-warmup", daemon=True)
            self._warmup_thread.start()

    # ----- compile telemetry & counted JITs -----

    def _compile_begin(self, label: str) -> None:
        """Record one XLA trace/compile. Runs inside jitted bodies, so cache hits never reach it."""
        with self._lock:
            self._compile_count += 1
            self._compile_state = "compiling"
            self._compile_label = label
            self._compile_started = time.monotonic()

    def _compile_finish(self) -> None:
        """Mark the latest compile done after its counted call returns."""
        with self._lock:
            if self._compile_state == "compiling":
                self._compile_state = "ready"
                self._compile_label = ""
                self._compile_started = None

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
        """Compile and dry-run one physics tick in the background without touching sim state."""
        cells = self._cells
        shape = tuple(int(s) for s in cells.material.shape)
        with self._lock:
            self._compile_state = "warming"
            self._compile_label = "physics"
            self._compile_started = time.monotonic()
        try:
            fn = self._get_phys_tick_fn(shape)
            out = fn(cells, jax.random.PRNGKey(self._seed), jnp.asarray(0, jnp.int32))
            jax.block_until_ready(out)
        except Exception:
            with self._lock:
                self._compile_state = "idle"
                self._compile_label = ""
                self._compile_started = None

    def start(self) -> None:
        """Start the background simulation thread."""
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Ask the thread to stop and wait up to `timeout` seconds for it."""
        with self._wake:
            self._stop = True
            self._wake.notify_all()
        self._thread.join(timeout)

    @property
    def _has_genome(self) -> bool:
        return self._loaded_genome is not None

    def _agent_kind_names(self) -> list[str]:
        kinds = _registry_agent_kinds()
        if self._has_genome and "genome" not in kinds:
            kinds.append("genome")
        return kinds

    def info(self) -> dict:
        """Return the fixed facts about this sandbox world for the page."""
        shape = [int(size) for size in np.asarray(self._cells.material).shape]
        return {
            "kind": "matter",
            "sandbox": True,
            "shape": shape,
            "layout": "zyx",
            "top_layout": "zx",
            "device": self._device,
            "cell_size_m": float(self._grid.cell_size_m),
            "tick_s": float(self._grid.tick_s),
            "physics_ticks": int(self._physics_ticks),
            "num_agents": int(self._capacity),
            "seed": int(self._seed),
            "max_steps_per_tick": MAX_STEPS_PER_TICK,
            "max_tps": float(self._max_tps),
            "overlays": list(render.OVERLAY_NAMES),
            "state_names": list(render.STATE_NAMES),
            "palette": render.palette_info(self._chem),
            "pass_names": _pass_names(),
            "presets": _preset_names(),
            "agent_kinds": self._agent_kind_names(),
            "has_genome": bool(self._has_genome),
        }

    def status(self) -> dict:
        """Return the current run status for the page."""
        with self._lock:
            return self._status_locked()

    def state(self, since_version: int = -1) -> tuple[int, bytes | None]:
        """Return (version, JSON) of the latest snapshot, or (version, None) if the caller has it."""
        with self._lock:
            if self._version == since_version or not self._snapshot_json:
                return self._version, None
            return self._version, self._snapshot_json

    def history(self, since_step: int = -1) -> list[dict]:
        """Return metrics rows with step greater than `since_step`."""
        with self._lock:
            return [row for row in self._history if row["step"] > since_step]

    def _status_locked(self) -> dict:
        if self._compile_state in ("compiling", "warming") and self._compile_started is not None:
            compile_elapsed = round(time.monotonic() - self._compile_started, 1)
        else:
            compile_elapsed = 0.0
        return {
            "status": self._status,
            "paused": self._paused,
            "step": int(self._step),
            "tick": int(self._tick),
            "epoch": int(self._epoch),
            "seed": int(self._seed),
            "device": self._device,
            "physics_ticks": int(self._physics_ticks),
            "compile_state": self._compile_state,
            "compile_label": self._compile_label,
            "compile_elapsed_s": float(compile_elapsed),
            "compile_count": int(self._compile_count),
            "last_step_ms": round(float(self._last_step_ms), 1),
            "steps_per_tick": int(self._steps_per_tick),
            "max_tps": float(self._max_tps),
            "steps_per_sec": round(self._sps, 1),
            "error": self._error,
            "pass_enabled": [bool(v) for v in self._pass_enabled],
            "pass_rates": [int(v) for v in self._pass_rates],
            "undo_depth": len(self._undo),
            "redo_depth": len(self._redo),
            "has_snapshot": self._snapshot is not None,
            "preset": self._preset,
            "agent_kinds": self._agent_kind_names(),
        }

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

    def _control_edit(self, cmd: dict) -> dict:
        edit = cmd.get("edit")
        if not isinstance(edit, dict):
            raise ValueError("edit must be an object")
        from evolutionary_neural_networks.matter.sandbox import apply_edit

        with self._edit_lock():
            new_cells = apply_edit(self._cells, edit, self._chem)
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

    def _make_agent(self, kind: str):
        from evolutionary_neural_networks.scenarios.sandbox_presets import make_sandbox_agent

        return make_sandbox_agent(kind, self._loaded_genome, self._loaded_cfg)

    def _new_carry(self, brain):
        self._rng_key, key = jax.random.split(self._rng_key)
        return brain.initialize_carry(key, None)

    def _ensure_brain(self, slot: int) -> tuple:
        entry = self._brains.get(slot)
        if entry is None:
            kind = self._kinds[slot] or "random"
            brain, params = self._make_agent(kind)
            entry = (brain, params, self._new_carry(brain))
            self._brains[slot] = entry
        return entry

    def _brain_apply(self, slot: int, brain):
        """Return a jitted `brain.apply`, shared by every brain of the same kind; eager apply is slow."""
        kind = self._kinds[slot] or "random"
        key = (kind, type(brain))
        with self._fn_lock:
            fn = self._brain_fns.get(key)
            if fn is None:
                fn = self._make_counted_jit(brain.apply, f"brain:{kind}")
                self._brain_fns[key] = fn
        return fn

    def _brain_vmap_apply(self, kind: str, brain):
        """Return a counted jit of `vmap(brain.apply)` over the fixed capacity, or None if it failed before."""
        key = (kind, type(brain))
        if key in self._brain_vmap_bad:
            return None
        with self._fn_lock:
            fn = self._brain_vmap_fns.get(key)
            if fn is None:
                fn = self._make_counted_jit(jax.vmap(brain.apply, in_axes=(0, 0, 0)), f"brain:{kind}")
                self._brain_vmap_fns[key] = fn
        return fn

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

    def _get_phys_tick_fn(self, shape):
        """Return the counted single-tick physics jit for one `(pass config, shape)`.

        The cache key never includes a tick count: multi-tick runs loop this
        one-tick fn with the same key and `tick + offset`, bit-identical to
        `matter.step.run_ticks`.
        """
        shape_key = tuple(int(s) for s in shape)
        cache_key = (self._pass_enabled, self._pass_rates, shape_key)
        with self._fn_lock:
            fn = self._phys_fns.get(cache_key)
            if fn is None:
                passes = tuple(p for p, on in zip(DEFAULT_PASSES, self._pass_enabled, strict=False) if on)
                filtered_rates = tuple(r for r, on in zip(self._pass_rates, self._pass_enabled, strict=False) if on)
                rates = None if all(r == 1 for r in filtered_rates) else filtered_rates
                chem = self._chem

                def run(c, k, t):
                    return run_tick(c, chem, k, t, passes=passes, rates=rates)

                fn = self._make_counted_jit(run, "physics")
                self._phys_fns[cache_key] = fn
        return fn

    def _run_physics_cells(self, cells: Cells, key, tick: int, n_ticks: int) -> Cells:
        """Run enabled physics passes for `n_ticks` through the single-tick jit (rate schedule applied)."""
        if n_ticks <= 0:
            return cells
        fn = self._get_phys_tick_fn(cells.material.shape)
        out = cells
        for offset in range(int(n_ticks)):
            out = fn(out, key, jnp.asarray(int(tick) + offset, jnp.int32))
        return out

    def _physics_loop_locked(self, cells: Cells, key, tick: int, n_ticks: int):
        """Run up to `n_ticks` single ticks with sub-step edit preemption. Step lock held on entry and exit.

        Returns `(cells, final_tick, aborted, yielded)`. Progress is committed to
        `self._cells` and `self._tick` at each preemption point so a waiting edit
        applies to the ticks already done; `aborted` means the scene generation
        changed during the yield (reset, preset, restore, or import) and the
        caller must not commit its stale state.
        """
        fn = self._get_phys_tick_fn(cells.material.shape)
        current = cells
        current_tick = int(tick)
        done = 0
        yielded = False
        while done < int(n_ticks):
            current = fn(current, key, jnp.asarray(current_tick, jnp.int32))
            current_tick += 1
            done += 1
            if done < int(n_ticks) and self._edits_waiting > 0:
                self._cells = current
                self._tick = current_tick
                gen = self._scene_gen
                self._yield_step_lock()
                yielded = True
                if self._scene_gen != gen:
                    return current, current_tick, True, yielded
                current = self._cells
                current_tick = int(self._tick)
        return current, current_tick, False, yielded

    def _agent_jits(self) -> tuple:
        """Jit sense, actions, and the fused effects-plus-metrics body once, under the counted wrapper."""
        if self._agent_fns is None:
            chem, cfg = self._chem, self._body_cfg

            def effects(bodies_1, cells_2, energy_before, health_before, expected_cost):
                bodies_2, crush_dmg = resolve_burial(bodies_1, cells_2, chem, cfg)
                bodies_3, reward_delta = apply_body_effects(
                    bodies_2, cells_2, chem, cfg, energy_before, health_before, expected_cost, crush_dmg
                )
                raw_eat = jnp.maximum(bodies_3.energy - energy_before + expected_cost, jnp.float32(0.0))
                food_eaten = jnp.where(bodies_3.health < health_before, jnp.float32(0.0), raw_eat)
                alive_count = bodies_3.alive.sum()
                denom = jnp.maximum(alive_count.astype(jnp.float32), jnp.float32(1.0))
                zero = jnp.float32(0.0)
                metrics = (
                    alive_count,
                    jnp.where(bodies_3.alive, bodies_3.energy, zero).sum() / denom,
                    jnp.where(bodies_3.alive, bodies_3.health, zero).sum() / denom,
                )
                return bodies_3, reward_delta, metrics, food_eaten

            self._agent_fns = (
                self._make_counted_jit(lambda c, b: sense_all(c, b, chem, cfg), "agents"),
                self._make_counted_jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k), "agents"),
                self._make_counted_jit(effects, "agents"),
            )
        return self._agent_fns

    def _brain_logits(self, alive, spatial, scalar, aim):
        """Return stacked `(capacity, 13)` logits, updating each alive slot's carry in `self._brains`.

        A group of at least two alive slots sharing one `(kind, brain type)` runs
        one cached vmapped apply over the fixed capacity (inactive slots filled
        from a donor slot and masked back); anything else falls back to per-slot
        jitted applies. The vmapped path is abandoned for a brain type that
        raises under `vmap`, so exotic brains keep the per-slot route.
        """
        alive_slots = [slot for slot in range(self._capacity) if alive[slot]]
        for slot in alive_slots:
            self._ensure_brain(slot)
        groups: dict = {}
        for slot in alive_slots:
            brain = self._brains[slot][0]
            groups.setdefault((self._kinds[slot] or "random", type(brain)), []).append(slot)
        best_key = None
        best_slots: list[int] = []
        for key, slots in groups.items():
            if len(slots) > len(best_slots):
                best_key, best_slots = key, slots
        if best_key is not None and len(best_slots) >= 2:
            stacked = self._brain_logits_vmap(best_key, best_slots, alive, spatial, scalar, aim)
            if stacked is not None:
                return stacked
        logits = [jnp.zeros((13,), jnp.float32) for _ in range(self._capacity)]
        for slot in alive_slots:
            brain, params, carry = self._brains[slot]
            obs = BrainObs(
                spatial=spatial[slot],
                scalar=scalar[slot],
                aim_features=aim[slot],
                reward_delta=self._last_reward[slot],
                born=jnp.bool_(False),
            )
            action, new_carry = self._brain_apply(slot, brain)(params, carry, obs)
            logits[slot] = jnp.asarray(action.logits, dtype=jnp.float32)
            self._brains[slot] = (brain, params, new_carry)
        return jnp.stack(logits) if logits else jnp.zeros((0, 13), jnp.float32)

    def _brain_logits_vmap(self, best_key, best_slots, alive, spatial, scalar, aim):
        """One vmapped brain pass over fixed capacity for the homogeneous group; None means use per-slot."""
        kind, _brain_type = best_key
        donor = best_slots[0]
        donor_brain, donor_params, donor_carry = self._brains[donor]
        vmap_fn = self._brain_vmap_apply(kind, donor_brain)
        if vmap_fn is None:
            return None
        group = set(best_slots)
        params_list = [self._brains[s][1] if s in group else donor_params for s in range(self._capacity)]
        carry_list = [self._brains[s][2] if s in group else donor_carry for s in range(self._capacity)]
        try:
            stacked_params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *params_list)
            stacked_carry = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *carry_list)
            obs = BrainObs(
                spatial=spatial,
                scalar=scalar,
                aim_features=aim,
                reward_delta=self._last_reward,
                born=jnp.zeros((self._capacity,), jnp.bool_),
            )
            actions, new_carry = vmap_fn(stacked_params, stacked_carry, obs)
        except Exception:
            self._brain_vmap_bad.add(best_key)
            return None
        alive_arr = jnp.asarray(alive)

        def mask(new_leaf, old_leaf):
            shape = (self._capacity,) + (1,) * (new_leaf.ndim - 1)
            return jnp.where(alive_arr.reshape(shape), new_leaf, old_leaf)

        masked_carry = jax.tree_util.tree_map(mask, new_carry, stacked_carry)
        for slot in best_slots:
            brain, params, _carry = self._brains[slot]
            self._brains[slot] = (brain, params, jax.tree_util.tree_map(lambda a, s=slot: a[s], masked_carry))
        logits = jnp.where(alive_arr[:, None], jnp.asarray(actions.logits, dtype=jnp.float32), jnp.float32(0.0))
        for slot in range(self._capacity):
            if not alive[slot] or slot in group:
                continue
            brain, params, carry = self._brains[slot]
            obs_slot = BrainObs(
                spatial=spatial[slot],
                scalar=scalar[slot],
                aim_features=aim[slot],
                reward_delta=self._last_reward[slot],
                born=jnp.bool_(False),
            )
            action, new_carry_slot = self._brain_apply(slot, brain)(params, carry, obs_slot)
            logits = logits.at[slot].set(jnp.asarray(action.logits, dtype=jnp.float32))
            self._brains[slot] = (brain, params, new_carry_slot)
        return logits

    def _agent_step_locked(self) -> dict | None:
        """One agent step (sense, brains, actions, physics, effects). Step lock held; None means aborted.

        With no living agents this is the physics-only fast path: the same
        `split(rng, 3)` discipline, but sense, actions, burial, and body
        effects never compile or run. With agents, edits preempt right after
        the action pass and between physics ticks; a scene change during a
        yield aborts the step without committing stale state.
        """
        alive = np.asarray(self._bodies.alive, dtype=bool)
        if not alive.any():
            next_key, _discard, phys_key = jax.random.split(self._rng_key, 3)
            cells, final_tick, aborted, _yielded = self._physics_loop_locked(
                self._cells, phys_key, int(self._tick), int(self._physics_ticks)
            )
            if aborted:
                return None
            self._cells = cells
            self._tick = final_tick
            self._step += 1
            self._rng_key = next_key
            return {"alive_count": 0, "energy_mean": None, "health_mean": None}
        sense_fn, act_fn, effects_fn = self._agent_jits()
        spatial, scalar, aim = sense_fn(self._cells, self._bodies)
        stacked = self._brain_logits(alive, spatial, scalar, aim)
        next_key, act_key, phys_key = jax.random.split(self._rng_key, 3)
        energy_before = self._bodies.energy
        health_before = self._bodies.health
        cells_1, bodies_1, expected_cost = act_fn(self._cells, self._bodies, stacked, act_key)
        if self._edits_waiting > 0:
            self._cells = cells_1
            self._bodies = bodies_1
            gen = self._scene_gen
            self._yield_step_lock()
            if self._scene_gen != gen:
                return None
            cells_1 = self._cells
            bodies_1 = self._bodies
        cells_2, final_tick, aborted, yielded = self._physics_loop_locked(
            cells_1, phys_key, int(self._tick), int(self._physics_ticks)
        )
        if aborted:
            return None
        effects_bodies = self._bodies if yielded else bodies_1
        bodies_3, reward_delta, metrics, _food_eaten = effects_fn(
            effects_bodies, cells_2, energy_before, health_before, expected_cost
        )
        alive_count, energy_mean, health_mean = metrics
        self._cells = cells_2
        self._bodies = bodies_3
        self._tick = final_tick
        self._step += 1
        self._rng_key = next_key
        self._last_reward = reward_delta
        return {"alive_count": alive_count, "energy_mean": energy_mean, "health_mean": health_mean}

    def step_once(self) -> None:
        """Run one agent step synchronously and publish the new snapshot and metrics row.

        Encoding happens after the step lock is released; an aborted step (a
        reset, preset, restore, or import preempted it) publishes nothing, so
        the newer scene snapshot stands.
        """
        started = time.perf_counter()
        with self._step_lock:
            metrics = self._agent_step_locked()
            captured = None if metrics is None else self._capture_publish(metrics)
        if captured is not None:
            self._publish_captured(captured)
        elapsed = time.perf_counter() - started
        rate = 1.0 / max(elapsed, 1e-6)
        with self._lock:
            self._compiled = True
            self._last_step_ms = round(elapsed * 1000.0, 1)
            self._sps = 0.8 * self._sps + 0.2 * rate if self._sps else rate

    def _physics_once(self, n_ticks: int) -> None:
        """Run `n_ticks` physics-only ticks synchronously (step counter unchanged) and publish."""
        with self._step_lock:
            next_key, phys_key = jax.random.split(self._rng_key, 2)
            cells, final_tick, aborted, _yielded = self._physics_loop_locked(
                self._cells, phys_key, int(self._tick), int(n_ticks)
            )
            captured = None
            if not aborted:
                self._cells = cells
                self._tick = final_tick
                self._rng_key = next_key
                captured = self._capture_publish(None)
        if captured is not None:
            self._publish_captured(captured)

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
        """Snapshot the publish inputs under the step lock and stamp them with the next sequence."""
        with self._lock:
            self._pub_seq += 1
            seq = self._pub_seq
        return (seq, int(self._step), int(self._tick), self._cells, self._bodies, metrics, from_host)

    def _publish_captured(self, captured) -> None:
        """Encode one captured state outside the step lock and store it unless a newer publish landed.

        One batched `device_get` pulls every field the snapshot needs (plus
        metrics); the monotonic sequence guard under `_lock` stops an older
        loop-step encode from overwriting a newer edit or reset snapshot.
        Host captures (reset) skip the device copy entirely.
        """
        seq, step, tick, cells, bodies, metrics, from_host = captured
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
            if seq < self._pub_published_seq:
                return
            self._pub_published_seq = seq
            self._snapshot_json = data
            self._version += 1
            if row is not None:
                self._history.append(row)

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
