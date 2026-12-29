"""Runs a material world for the viewer (ADR 0012, build step 3b).

`MatterSimulation` has the methods that `ViewerServer` calls (`info`,
`status`, `state`, `history`, `control`), the same as `SandboxSimulation`
in `viewer/sandbox/sim.py`, so the server can serve either. Construction starts no thread.
"""

from __future__ import annotations

import json
import pathlib
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.environments.spawn import safe_spawn_spots, spread_spawns
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.viewer import render
from evolutionary_neural_networks.viewer.limits import MAX_SEED, MAX_STEPS_PER_TICK, check_int, check_tps
from evolutionary_neural_networks.viewer.saved_genome import load_saved_genome, resolve_physics_ticks

DEFAULT_SHAPE = (32, 16, 32)
DEFAULT_AGENTS = 4
DEFAULT_PHYSICS_TICKS = 4
DEFAULT_STEPS_PER_TICK = 1
DEFAULT_MAX_TPS = 30.0


@dataclass(frozen=True)
class MatterSimConfig:
    """Fixed facts of one matter viewer run: grid size, agents, and speed.

    `physics_ticks` of `None` takes the value saved with the genome, or `DEFAULT_PHYSICS_TICKS`.
    """

    size_x: int = DEFAULT_SHAPE[0]
    size_y: int = DEFAULT_SHAPE[1]
    size_z: int = DEFAULT_SHAPE[2]
    num_agents: int = DEFAULT_AGENTS
    physics_ticks: int | None = None
    seed: int = 42
    steps_per_tick: int = DEFAULT_STEPS_PER_TICK
    max_tps: float = DEFAULT_MAX_TPS
    genome_path: pathlib.Path | None = None


def build_demo_cells(grid: Config, chem: Chemistry, seed: int) -> tuple[Cells, np.ndarray | None]:
    """Build a seeded demo terrain and spawn candidates (None if none qualify).

    Terrain comes from the shared ecosystem generator in
    `scenarios.environments.ecosystem`. Spawn candidates come from the shared
    `safe_spawn_spots` rule: passable interior cells above a safe solid floor.
    """
    cells = build_ecosystem_cells(grid, chem, seed)
    spots = safe_spawn_spots(cells, chem)
    return cells, spots if len(spots) else None


def build_demo_start(grid: Config, chem: Chemistry, seed: int, agents: int) -> tuple[Cells, np.ndarray | None]:
    """Return a demo terrain and spread starts, or None when there are too few safe cells."""
    cells, spots = build_demo_cells(grid, chem, seed)
    return cells, spread_spawns(spots, agents) if spots is not None and len(spots) >= agents else None


class MatterSimulation:
    """A material world stepped by a background thread."""

    def __init__(self, config: MatterSimConfig, *, chem=None, brain=None, history_len: int = 2000):
        """Store the config and catalog."""
        self._config = config
        self._chem = chem if chem is not None else compile_catalog()
        saved = None if config.genome_path is None else load_saved_genome(config.genome_path)
        if saved is not None:
            self._chem = saved.chemistry(self._chem)
        self._loaded_genome = None if saved is None else saved.genome
        if brain is not None:
            self._brain = brain
        elif saved is not None:
            self._brain = make_brain(saved.brain)
        else:
            self._brain = make_brain(matter_brain_config())
        self._world_cfg = WorldConfig(
            grid=Config(config.size_x, config.size_y, config.size_z),
            body=BodyConfig() if saved is None else saved.body,
            max_agents=config.num_agents,
            physics_ticks=resolve_physics_ticks(config.physics_ticks, saved, DEFAULT_PHYSICS_TICKS),
            fluid_flow=saved is not None and bool(saved.fluid_flow),
        )
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._paused = False
        self._steps_per_tick = check_int(config.steps_per_tick, 1, MAX_STEPS_PER_TICK, "steps_per_tick")
        self._max_tps = check_tps(config.max_tps)
        self._seed = check_int(config.seed, 0, MAX_SEED, "seed")
        self._reset_seed: int | None = None
        self._stop = False
        self._status = "starting"
        self._error: str | None = None
        self._step = self._tick = self._epoch = self._control_gen = self._pending_steps = 0
        self._sps = 0.0
        self._version = 0  # snapshot version, bumped on each publish
        self._snapshot_json = b""
        self._history: deque[dict] = deque(maxlen=history_len)
        self._state = self._genomes = None
        self._step_fn = self._advance
        self._thread = threading.Thread(target=self._loop, name="matter-sim", daemon=True)

    def start(self) -> None:
        """Start the background simulation thread."""
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Ask the thread to stop and wait up to `timeout` seconds for it."""
        with self._wake:
            self._stop = True
            self._wake.notify_all()
        self._thread.join(timeout)

    def control(self, cmd: dict) -> dict:
        """Apply one page command: pause, resume, step, reset (optional seed), or set speeds."""
        action = cmd.get("action")
        with self._wake:
            if action == "pause":
                self._paused = True
                if self._status not in ("error", "stopped"):
                    self._status = "paused"
            elif action == "resume":
                self._paused = False
                self._pending_steps = 0
                if self._status not in ("error", "stopped"):
                    self._status = "running"
            elif action == "step":
                self._paused = True
                self._pending_steps += 1
            elif action == "reset":
                self._reset_seed = check_int(cmd.get("seed", self._seed), 0, MAX_SEED, "seed")
            elif action == "set":
                steps = (
                    check_int(cmd["steps_per_tick"], 1, MAX_STEPS_PER_TICK, "steps_per_tick")
                    if "steps_per_tick" in cmd
                    else None
                )
                tps = check_tps(cmd["max_tps"]) if "max_tps" in cmd else None
                if steps is None and tps is None:
                    raise ValueError("set needs steps_per_tick and/or max_tps")
                if steps is not None:
                    self._steps_per_tick = steps
                if tps is not None:
                    self._max_tps = tps
            else:
                raise ValueError(f"unknown action: {action!r}")
            self._control_gen += 1
            self._wake.notify_all()
            return self._status_locked()

    def info(self) -> dict:
        """Return the fixed facts about this world for the page."""
        cfg = self._config
        return {
            "kind": "matter",
            "shape": [cfg.size_x, cfg.size_y, cfg.size_z],
            "layout": "zyx",
            "top_layout": "zx",
            "cell_size_m": float(self._world_cfg.grid.cell_size_m),
            "tick_s": float(self._world_cfg.grid.tick_s),
            "physics_ticks": int(self._world_cfg.physics_ticks),
            "num_agents": int(cfg.num_agents),
            "seed": int(self._seed),
            "max_steps_per_tick": MAX_STEPS_PER_TICK,
            "max_tps": float(cfg.max_tps),
            "overlays": list(render.OVERLAY_NAMES),
            "state_names": list(render.STATE_NAMES),
            "palette": render.palette_info(self._chem),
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
        return {
            "status": self._status,
            "paused": self._paused,
            "step": self._step,
            "tick": self._tick,
            "epoch": self._epoch,
            "seed": self._seed,
            "steps_per_tick": self._steps_per_tick,
            "max_tps": float(self._max_tps),
            "steps_per_sec": round(self._sps, 1),
            "error": self._error,
        }

    def reset_state(self, seed: int | None = None) -> None:
        """Build a fresh world from `seed` (default: the current seed) and publish it."""
        seed = check_int(self._seed if seed is None else seed, 0, MAX_SEED, "seed")
        cells, spawn_pos = build_demo_start(self._world_cfg.grid, self._chem, seed, self._config.num_agents)
        state = init_world(self._world_cfg, self._chem, self._brain, rng.key(seed), spawn_pos=spawn_pos, cells=cells)
        if self._loaded_genome is not None:
            genomes = tile_genome(self._loaded_genome, self._config.num_agents)
        elif callable(getattr(self._brain, "init", None)):
            genomes = random_population(self._brain, self._config.num_agents, seed)
        else:  # a stub brain without init ignores its genome entries
            genomes = torch.zeros((self._config.num_agents,), dtype=torch.float32)
        with self._lock:
            self._state = state
            self._genomes = genomes
            self._seed = seed
            self._error = None
            self._history.clear()
            self._epoch += 1
        self._publish(state, None)

    def _advance(self, state, genomes):
        return step_world(state, genomes, self._chem, self._brain, self._world_cfg)

    def step_once(self) -> None:
        """Run one agent step synchronously and publish the new snapshot and metrics row."""
        if self._state is None:
            self.reset_state()
        started = time.perf_counter()
        new_state, metrics = self._step_fn(self._state, self._genomes)
        self._state = new_state
        self._publish(new_state, metrics)
        self._record_speed(started)

    def _record_speed(self, started: float) -> None:
        rate = 1.0 / max(time.perf_counter() - started, 1e-6)
        with self._lock:
            self._sps = 0.8 * self._sps + 0.2 * rate if self._sps else rate

    def _encode_snapshot(self, state) -> dict:
        return render.encode_snapshot(state, self._chem)

    def _publish(self, state, metrics: dict | None) -> None:
        payload = self._encode_snapshot(state)
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        row = render.metrics_row(payload["step"], payload["tick"], metrics) if metrics is not None else None
        with self._lock:
            self._step = int(payload["step"])
            self._tick = int(payload["tick"])
            self._snapshot_json = data
            self._version += 1
            if row is not None:
                self._history.append(row)

    def _loop(self) -> None:
        with self._chem.color.device:
            self._run_loop()

    def _run_loop(self) -> None:
        try:
            with self._lock:
                self._status = "initializing"
            self.reset_state(self._seed)
            while True:
                with self._wake:
                    while not self._stop and self._reset_seed is None and self._paused and self._pending_steps == 0:
                        self._status = "paused"
                        self._wake.wait()
                    if self._stop:
                        self._status = "stopped"
                        return
                    seed, self._reset_seed = self._reset_seed, None
                    n = self._steps_per_tick
                    gen = self._control_gen
                    if seed is None and self._paused:
                        self._pending_steps -= 1
                    self._status = "running"
                if seed is not None:
                    self.reset_state(seed)
                    continue
                started = time.perf_counter()
                for _ in range(n):
                    self.step_once()
                    with self._lock:
                        if self._control_gen != gen or self._stop:
                            break
                elapsed = time.perf_counter() - started
                if self._max_tps > 0 and elapsed < 1.0 / self._max_tps:
                    with self._wake:  # any control command wakes this early
                        self._wake.wait(1.0 / self._max_tps - elapsed)
        except Exception:
            with self._lock:
                self._status = "error"
                self._error = traceback.format_exc(limit=5)
            raise
