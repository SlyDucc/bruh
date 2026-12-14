"""Runs a material sandbox world for the viewer.

`SandboxSimulation` matches the `viewer/matter_sim.py` duck interface
(`info()` / `status()` / `state(v)` / `history(since)` / `control(cmd)` /
`start()` / `stop()`) and adds the sandbox surface (edits, undo/redo,
snapshot, passes, presets, agent spawn/remove, inspection, `.npz`
scene import/export). Control dispatch lives in `sandbox/controls.py`,
publishing and the step loop in `sandbox/publish.py`, status and reads
in `sandbox/state.py`, and physics and brains in `sandbox/runner.py`.
"""

from __future__ import annotations

import contextlib
import io
import pathlib
import threading
import time
from collections import deque
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import DEFAULT_CATALOG_DIR, Chemistry, compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES
from evolutionary_neural_networks.viewer.sandbox.controls import (
    MAX_PHYSICS_TICKS,
    MAX_SEED,
    SandboxControlsMixin,
    _check_int,
    _check_tps,
)
from evolutionary_neural_networks.viewer.sandbox.publish import SandboxPublishMixin
from evolutionary_neural_networks.viewer.sandbox.runner import SandboxRunnerMixin, _empty_bodies, _resize_bodies
from evolutionary_neural_networks.viewer.sandbox.state import MAX_STEPS_PER_TICK, SandboxStateMixin

DEFAULT_SHAPE = (32, 16, 32)
DEFAULT_PHYSICS_TICKS = 4
DEFAULT_STEPS_PER_TICK = 1
DEFAULT_MAX_TPS = 30.0
DEFAULT_CAPACITY_FLOOR = 8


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
    catalog_dir: pathlib.Path = DEFAULT_CATALOG_DIR
    genome_path: pathlib.Path | None = None
    preset: str | None = "empty"
    warmup: bool = False


class SandboxSimulation(SandboxStateMixin, SandboxRunnerMixin, SandboxControlsMixin, SandboxPublishMixin):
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
            from evolutionary_neural_networks.brains.genome_io import load_genome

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
        self._reset_slots()
        self._rng_key = jax.random.PRNGKey(self._seed)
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
            from evolutionary_neural_networks.viewer.sandbox.presets import build_preset_scene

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

    # ----- sandbox reads -----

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
            from evolutionary_neural_networks.viewer.sandbox.presets import build_preset_scene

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
            self._reset_slots()
            self._scene_gen += 1
        self._undo.clear()
        self._redo.clear()
        self._snapshot = None
        with self._lock:
            self._history.clear()
            self._epoch += 1
        return self._capture_publish(None, from_host=True)
