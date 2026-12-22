"""Own sandbox runtime state and commit validated scene, slot and pass changes."""

from __future__ import annotations

import contextlib
import io
import threading
import time
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Config, FluidCells, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.fluids.flow import enable_flow
from evolutionary_neural_networks.matter.sandbox import empty_bodies
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, pass_rates_for_ticks
from evolutionary_neural_networks.viewer.limits import MAX_SEED, MAX_STEPS_PER_TICK, check_int, check_tps
from evolutionary_neural_networks.viewer.sandbox.body_slots import resize_bodies
from evolutionary_neural_networks.viewer.sandbox.brain_runner import SandboxBrainRunner
from evolutionary_neural_networks.viewer.sandbox.controls import MAX_PHYSICS_TICKS, SandboxControls
from evolutionary_neural_networks.viewer.sandbox.edit_history import EditHistory
from evolutionary_neural_networks.viewer.sandbox.loop import SandboxLoop
from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublisher
from evolutionary_neural_networks.viewer.sandbox.runner import SandboxRunner
from evolutionary_neural_networks.viewer.sandbox.settings import (
    DEFAULT_CAPACITY_FLOOR,
    DEFAULT_PHYSICS_TICKS,
    SandboxSimConfig,
)
from evolutionary_neural_networks.viewer.sandbox.view import SandboxView, _pass_names
from evolutionary_neural_networks.viewer.saved_genome import load_saved_genome, resolve_physics_ticks


class SandboxState:
    """Own the scene and the agent lifecycle under the step lock."""

    def __init__(
        self,
        config: SandboxSimConfig,
        *,
        chem: Chemistry | None = None,
        history_len: int = 2000,
    ):
        """Store the config and catalog, build the initial scene. No compile, no thread start."""
        self._config = config
        saved = None if config.genome_path is None else load_saved_genome(config.genome_path)
        saved_flow = None if saved is None else saved.fluid_flow
        self._fluid_flow = bool(saved_flow if config.fluid_flow is None else config.fluid_flow)
        self._chem = chem if chem is not None else compile_catalog(config.catalog_dir)
        self._empty_mask = np.asarray(self._chem.empty, dtype=bool)
        self._body_cfg = BodyConfig() if saved is None else saved.body
        self._loaded_genome = None if saved is None else saved.genome
        self._loaded_cfg = None if saved is None else saved.brain
        self._grid = Config(config.size_x, config.size_y, config.size_z)
        self._capacity = max(int(config.num_agents), DEFAULT_CAPACITY_FLOOR)
        self._steps_per_tick = check_int(config.steps_per_tick, 1, MAX_STEPS_PER_TICK, "steps_per_tick")
        self._max_tps = check_tps(config.max_tps)
        self._seed = check_int(config.seed, 0, MAX_SEED, "seed")
        ticks = resolve_physics_ticks(config.physics_ticks, saved, DEFAULT_PHYSICS_TICKS)
        self._start_ticks = self._physics_ticks = check_int(ticks, 1, MAX_PHYSICS_TICKS, "physics_ticks")
        self._device = "gpu" if jax.default_backend() in ("gpu", "cuda", "rocm") else "cpu"

        self._init_runtime_fields(history_len)
        self.view = SandboxView(self)
        self.runner = SandboxRunner(self)
        self.brain_runner = SandboxBrainRunner(self)
        self.controls = SandboxControls(self)
        self.publisher = SandboxPublisher(self)
        self.loop = SandboxLoop(self)
        self._build_initial_scene()

    def _init_runtime_fields(self, history_len: int) -> None:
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
        self._edits = EditHistory()
        self._snapshot = None
        self._brains: dict[int, tuple] = {}
        self._changed_slots: set[int] = set()  # Slots with a new occupant since the current step began.
        self._reset_slots()
        self._rng_key = jax.random.PRNGKey(self._seed)
        self._pass_enabled: tuple[bool, ...] = (True,) * len(DEFAULT_PASSES)
        self._pass_rates: tuple[int, ...] = pass_rates_for_ticks(self._physics_ticks)
        self._preset: str | None = None
        self._phys_fns: dict = {}
        self._agent_fns: tuple | None = None
        self._brain_fns: dict = {}
        self._brain_vmap_fns: dict = {}
        self._brain_vmap_bad: set = set()
        self._fn_lock = threading.Lock()
        self._edits_waiting = 0
        self._boundary_waiting = 0
        self._mid_step = False
        self._compiled = False
        self._scene_gen = 0
        self._pub_seq = 0
        self._pub_published_seq = 0
        self._compile_count = 0
        self._compile_state = "idle"
        self._compile_label = ""
        self._compile_started: float | None = None
        self._last_step_ms = 0.0

    def _prepare_cells(self, cells):
        return enable_flow(cells, self._chem) if self._fluid_flow else cells

    def _build_initial_scene(self) -> None:
        """Build the preset or empty initial scene and the sim thread handle (called from `__init__`)."""
        if self._config.preset is not None:
            self._apply_scene_locked(self._preset_scene(self._config.preset, self._grid, self._seed))
        else:
            self._cells = self._prepare_cells(initial_cells(self._grid, self._chem))
            self._bodies = empty_bodies(self._capacity, self._body_cfg)

        self._thread = threading.Thread(target=self.loop.run, name="sandbox-sim", daemon=True)
        self._warmup_thread: threading.Thread | None = None
        self._want_warmup = bool(self._config.warmup)

    def _preset_scene(self, name: str, grid: Config, seed: int):
        """Build preset `name` at the physics ticks this sandbox started with."""
        from evolutionary_neural_networks.viewer.sandbox.presets import build_preset_scene

        return build_preset_scene(
            name, grid, self._chem, seed=seed, max_agents=self._capacity, physics_ticks=self._start_ticks
        )

    # ----- lock and yield primitives (any thread) -----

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

    @contextlib.contextmanager
    def _step_boundary(self):
        """Hold the step lock between two whole steps.

        `_edit_lock` can enter a step between its actions and its physics, when the bodies have acted but the
        cells, tick, and rng key are still from the step before.
        """
        with self._lock:
            self._boundary_waiting += 1
        try:
            self._step_lock.acquire()
            while self._mid_step:
                self._step_lock.release()
                time.sleep(0.001)
                self._step_lock.acquire()
        finally:
            with self._wake:
                self._boundary_waiting -= 1
                self._wake.notify_all()
        try:
            yield
        finally:
            self._step_lock.release()

    def _yield_to_edits(self) -> None:
        """Between steps, let threads that wait for the step lock go first, so a running world stays editable."""
        with self._wake:
            while (self._edits_waiting or self._boundary_waiting) and not self._stop:
                self._wake.wait(0.05)

    def _yield_step_lock(self) -> None:
        """Release the step lock inside a step, let waiting edits run, then reacquire it. Caller holds it on entry."""
        self._mid_step = True
        self._step_lock.release()
        try:
            with self._wake:
                while self._edits_waiting and not self._stop:
                    self._wake.wait(0.05)
        finally:
            self._step_lock.acquire()
            self._mid_step = False

    # ----- sandbox reads -----

    def export_scene_bytes(self) -> bytes:
        """Serialize the current scene to `.npz` bytes (slice 1 `save_scene`)."""
        from evolutionary_neural_networks.matter.sandbox import save_scene

        with self._step_boundary():
            scene = self._make_scene()
        buf = io.BytesIO()
        save_scene(buf, scene, self._chem)
        return buf.getvalue()

    def import_scene_bytes(self, raw: bytes) -> None:
        """Replace the current world with a `.npz` scene from `load_scene` and publish it."""
        from evolutionary_neural_networks.matter.sandbox import load_scene

        scene = load_scene(io.BytesIO(bytes(raw)), self._chem, fluid_flow=self._config.fluid_flow)
        self._check_agent_kinds(scene)
        with self._edit_lock():
            self._apply_scene_locked(scene, imported=True)
            self._edits.clear()
            self._snapshot = None
            with self._lock:
                self._history.clear()
                self._epoch += 1
            captured = self.publisher._capture_publish(None)
        self.publisher._publish_captured(captured)
        with self._wake:
            self._wake.notify_all()

    def _check_agent_kinds(self, scene) -> None:
        """Refuse a scene with a living agent that this sandbox cannot build, before it replaces the world."""
        known = self.view._agent_kind_names()
        alive = np.asarray(scene.bodies.alive, dtype=bool)[: self._capacity]
        for kind, living in zip(scene.agent_kinds or (), alive, strict=False):
            if living and kind == "genome" and not self.view._has_genome:
                raise ValueError("the scene has a genome agent: start the sandbox with a genome to open it")
            if living and kind and kind not in known:
                raise ValueError(f"unknown agent kind in the scene: {kind!r}")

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

    def _apply_scene_locked(self, scene, preset: str | None = None, *, imported: bool = False) -> None:
        """Adopt a slice 1 `Scene` as the current world. Call with the step lock held (or in `__init__`)."""
        bodies = resize_bodies(scene.bodies, self._capacity, self._body_cfg.inventory_size)
        seed, tick, step = int(scene.seed), int(scene.tick), int(scene.step)
        enabled = [bool(v) for v in (scene.pass_enabled or ())]
        rates = [int(v) for v in (scene.pass_rates or ())]
        size = len(self._pass_enabled)
        if any(rate < 1 or rate > 2**31 - 1 for rate in rates):
            raise ValueError("invalid scene pass rate")
        ticks = int(scene.physics_ticks or 0)
        if imported:
            self._fluid_flow = isinstance(scene.cells, FluidCells)
        self._cells, self._bodies = self._prepare_cells(scene.cells), bodies
        self._seed, self._tick, self._step = seed, tick, step
        self._pass_enabled = tuple((enabled + [True] * size)[:size])
        self._pass_rates = tuple((rates + [1] * size)[:size])
        if 1 <= ticks <= MAX_PHYSICS_TICKS:
            self._physics_ticks = ticks
        self._scene_gen += 1
        self._rng_key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(self._seed)
        kinds = [kind or None for kind in (scene.agent_kinds or ())]
        self._reset_slots(kinds)
        self._preset = preset if preset is not None else scene.preset

    # ----- stepping -----

    def _reset_slots(self, kinds: list[str | None] | None = None) -> None:
        """Reset all agent state outside the bodies when clearing or loading a scene."""
        self._kinds = ((kinds or []) + [None] * self._capacity)[: self._capacity]
        self._brains.clear()
        self._last_reward = jnp.zeros((self._capacity,), jnp.float32)

    def reset_state(self, seed: int | None = None) -> None:
        """Build a fresh world from `seed` (default: the current seed) and publish it synchronously."""
        seed = check_int(self._seed if seed is None else seed, 0, MAX_SEED, "seed")
        with self._edit_lock():
            captured = self._reset_locked(seed)
            self.publisher._publish_captured(captured)
        with self._wake:
            self._control_gen += 1
            self._wake.notify_all()

    def _reset_locked(self, seed: int):
        """Reset the world under the step lock and capture its host publish. Returns the capture."""
        if self._preset is not None:
            grid = Config(*[int(s) for s in np.asarray(self._cells.material).shape])
            self._apply_scene_locked(self._preset_scene(self._preset, grid, seed))
        else:
            self._cells = self._prepare_cells(initial_cells(self._grid, self._chem))
            self._bodies = empty_bodies(self._capacity, self._body_cfg)
            self._seed = seed
            self._tick = 0
            self._step = 0
            self._rng_key = jax.random.PRNGKey(seed)
            self._reset_slots()
            self._scene_gen += 1
        self._edits.clear()
        self._snapshot = None
        with self._lock:
            self._history.clear()
            self._epoch += 1
        return self.publisher._capture_publish(None, from_host=True)

    def _apply_passes(self, cmd: dict) -> None:
        names = _pass_names()
        enabled, rates = self._pass_enabled, self._pass_rates
        if "enabled" in cmd and cmd["enabled"] is not None:
            enabled = tuple(self.controls._parse_pass_value(cmd["enabled"], enabled, names, "enabled"))
        if "rates" in cmd and cmd["rates"] is not None:
            rates = tuple(self.controls._parse_pass_value(cmd["rates"], rates, names, "rates"))
        self._pass_enabled, self._pass_rates = enabled, rates

    def _apply_set(self, cmd: dict) -> None:
        """Validate and store the `set` command fields. Caller holds `_wake`."""
        steps = (
            check_int(cmd["steps_per_tick"], 1, MAX_STEPS_PER_TICK, "steps_per_tick")
            if "steps_per_tick" in cmd
            else None
        )
        tps = check_tps(cmd["max_tps"]) if "max_tps" in cmd else None
        ticks = (
            check_int(cmd["physics_ticks"], 1, MAX_PHYSICS_TICKS, "physics_ticks") if "physics_ticks" in cmd else None
        )
        if steps is None and tps is None and ticks is None:
            raise ValueError("set needs steps_per_tick and/or max_tps and/or physics_ticks")
        if steps is not None:
            self._steps_per_tick = steps
        if tps is not None:
            self._max_tps = tps
        if ticks is not None:
            if self._pass_rates == pass_rates_for_ticks(self._physics_ticks):  # Keep rates that the page changed.
                self._pass_rates = pass_rates_for_ticks(ticks)
            self._physics_ticks = ticks

    def _make_agent(self, kind: str):
        from evolutionary_neural_networks.viewer.sandbox.agent_kinds import make_sandbox_agent

        return make_sandbox_agent(kind, self._loaded_genome, self._loaded_cfg, self._body_cfg.vision_rays)

    def _new_carry(self, brain):
        next_key, key = jax.random.split(self._rng_key)
        carry = brain.initialize_carry(key, None)
        self._rng_key = next_key
        return carry

    def _ensure_brain(self, slot: int) -> tuple:
        entry = self._brains.get(slot)
        if entry is None:
            kind = self._kinds[slot] or "random"
            brain, params = self._make_agent(kind)
            entry = (brain, params, self._new_carry(brain))
            self._brains[slot] = entry
        return entry

    def _set_slot(self, bodies: Bodies, slot: int, kind: str | None, entry: tuple | None) -> None:
        """Start a fresh reward history whenever a slot changes occupants."""
        check_int(slot, 0, self._capacity - 1, "slot")
        if (kind is None) != (entry is None):
            raise ValueError("slot kind and brain must change together")
        reward = self._last_reward.at[slot].set(0)
        self._bodies, self._last_reward = bodies, reward
        self._kinds[slot] = kind
        self._changed_slots.add(slot)
        if entry is None:
            self._brains.pop(slot, None)
        else:
            self._brains[slot] = entry

    def _apply_remove(self, cmd: dict) -> None:
        slot = check_int(cmd.get("slot"), 0, self._capacity - 1, "slot")
        alive = np.array(self._bodies.alive, dtype=bool)
        alive[slot] = False
        self._set_slot(self._bodies.replace(alive=jnp.asarray(alive)), slot, None, None)

    def _apply_clear_agents(self) -> None:
        alive = np.zeros((self._capacity,), dtype=bool)
        self._bodies = self._bodies.replace(alive=jnp.asarray(alive))
        self._reset_slots()

    def update_carry(self, slot, carry):
        brain, params, _ = self._brains[slot]
        self._brains[slot] = (brain, params, carry)

    def update_bodies(self, bodies, rewards=None):
        if bodies.alive.shape != (self._capacity,):
            raise ValueError("unexpected number of body slots")
        if rewards is not None and rewards.shape != bodies.alive.shape:
            raise ValueError("reward count must match body slots")
        self._bodies = bodies
        if rewards is not None:
            self._last_reward = rewards
