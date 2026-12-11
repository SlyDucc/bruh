"""Runs a material world for the viewer (ADR 0012, build step 3b).

`MatterSimulation` matches the `viewer/sim.py` duck interface, so
`ViewerServer` can serve either. Construction compiles no JAX and
starts no thread. Terrain materials come by name via `_mat_id`.
"""

from __future__ import annotations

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

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.matter import render
from evolutionary_neural_networks.matter.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world

DEFAULT_SHAPE = (32, 16, 32)
DEFAULT_AGENTS = 4
DEFAULT_PHYSICS_TICKS = 4
DEFAULT_STEPS_PER_TICK = 1
DEFAULT_MAX_TPS = 10.0
MAX_STEPS_PER_TICK = 64
MIN_MAX_TPS = 0.5
MAX_MAX_TPS = 30.0
MAX_SEED = 2**32 - 1
CATALOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "matter" / "catalog"


def _mat_id(chem: Chemistry, name: str) -> int:
    """Return the catalog id for `name`, raising a clear error if it is missing."""
    try:
        return chem.names.index(name)
    except ValueError:
        raise ValueError(f"material {name!r} is not in the catalog ({', '.join(chem.names)})") from None


@dataclass(frozen=True)
class MatterSimConfig:
    """Fixed facts of one matter viewer run: grid size, agents, and speed."""

    size_x: int = DEFAULT_SHAPE[0]
    size_y: int = DEFAULT_SHAPE[1]
    size_z: int = DEFAULT_SHAPE[2]
    num_agents: int = DEFAULT_AGENTS
    physics_ticks: int = DEFAULT_PHYSICS_TICKS
    seed: int = 42
    steps_per_tick: int = DEFAULT_STEPS_PER_TICK
    max_tps: float = DEFAULT_MAX_TPS
    catalog_dir: pathlib.Path = CATALOG_DIR


def _spawn_candidates(material: np.ndarray, chem: Chemistry, fire_id: int, water_id: int) -> np.ndarray | None:
    """Return passable interior cells above a safe solid floor, or None if none qualify."""
    passable = np.asarray(is_passable(jnp.asarray(material, jnp.uint8), chem), dtype=bool)
    below_passable = np.ones_like(passable)
    below_passable[:, 1:, :] = passable[:, :-1, :]
    below_material = np.pad(material, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1, :]
    interior = np.zeros_like(passable)
    interior[1:-1, 1:-1, 1:-1] = True
    safe = (
        interior
        & passable
        & ~below_passable
        & (below_material != fire_id)
        & (below_material != water_id)
        & (material != fire_id)
        & (material != water_id)
    )
    spots = np.argwhere(safe).astype(np.int32)
    return spots if len(spots) else None


def build_demo_cells(grid: Config, chem: Chemistry, seed: int) -> tuple[Cells, np.ndarray | None]:
    """Build a seeded demo terrain and spawn candidates (None if none qualify).

    Big grids add floor, pond, sand, plants, and fire; small grids stay plain.
    """
    size_x, size_y, size_z = grid.size_x, grid.size_y, grid.size_z
    rng = np.random.default_rng(int(seed))
    ids = {
        name: _mat_id(chem, name) for name in ("air", "soil", "rock", "water", "sand", "plant", "fruit", "wood", "fire")
    }
    base = initial_cells(grid, chem)
    material = np.asarray(base.material, dtype=np.uint8).copy()
    burn = np.zeros(material.shape, dtype=np.uint8)
    if size_x - 2 >= 6 and size_y - 2 >= 6 and size_z - 2 >= 6:
        floor_t = min(3, size_y - 2)
        floor_top = floor_t  # soil occupies y=1..floor_top (y=0 is the shell)
        surf = floor_top + 1  # first row above the floor, where features sit
        material[1:-1, 1 : floor_top + 1, 1:-1] = ids["soil"]
        material[1:-1, surf, 1:-1][rng.random((size_x - 2, size_z - 2)) < 0.18] = ids["soil"]
        material[1:4, floor_top, 1:3] = ids["rock"]  # rock ridge, low-x low-z corner
        material[1, surf, 1] = material[2, surf, 1] = ids["rock"]
        pond_x0, pond_z1 = size_x // 2, size_z // 2  # pond carved into the floor, high x low z
        pond_y0 = floor_top - min(2, floor_t) + 1  # keep soil below the water when there is room
        material[pond_x0 : size_x - 1, pond_y0 : floor_top + 1, 1 : pond_z1 + 1] = ids["water"]
        material[pond_x0 : size_x - 1, surf, 1 : pond_z1 + 1] = ids["air"]  # open air above the pond
        sand_x = size_x // 2 - 1  # suspended sand pile, so settling shows at once
        material[sand_x - 1 : sand_x + 2, surf, size_z - 3 : size_z - 1] = ids["sand"]
        material[sand_x, surf + 1, size_z - 3] = material[sand_x, surf + 1, size_z - 2] = ids["sand"]
        for x, z in [(2, size_z - 3), (2, size_z - 2), (3, size_z - 3)]:  # wood block opposite the pond
            material[x, surf, z] = ids["wood"]
        fire_pos = (3, surf, size_z - 2)
        material[fire_pos] = ids["fire"]
        burn[fire_pos] = min(int(np.asarray(chem.burn_ticks)[ids["fire"]]), 255)
        plant_spots = [(pond_x0 - 1, z) for z in range(1, pond_z1 + 1)]
        plant_spots += [(x, pond_z1 + 1) for x in range(pond_x0, size_x - 1)]
        picks = rng.choice(len(plant_spots), size=min(5, len(plant_spots)), replace=False)
        for pick in picks:
            x, z = plant_spots[int(pick)]
            for y in range(surf, surf + int(rng.integers(1, 3))):
                material[x, y, z] = ids["plant"]
        for pick in picks[:2]:  # fruit on the soil floor beside the first plants
            x, z = plant_spots[int(pick)]
            beside = [(x, z + 1), (x + 1, z)]
            spot = next(
                (
                    c
                    for c in beside
                    if material[c[0], floor_top, c[1]] == ids["soil"] and material[c[0], surf, c[1]] == ids["air"]
                ),
                None,
            )
            if spot is not None:
                material[spot[0], surf, spot[1]] = ids["fruit"]
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    cells = base.replace(material=jnp.asarray(material, jnp.uint8), temp=temp, burn=jnp.asarray(burn, jnp.uint8))
    return cells, _spawn_candidates(material, chem, ids["fire"], ids["water"])


def make_random_genomes(brain, count: int, seed: int):
    """Return `count` independent random genomes for `brain` from `seed`."""
    obs = BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.zeros((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), jnp.bool_),
    )
    keys = jax.random.split(jax.random.PRNGKey(int(seed)), int(count))

    def make_one(key):
        return brain.init(key, brain.initialize_carry(key, None), obs)

    return jax.vmap(make_one)(keys)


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


def _even_picks(count: int, total: int) -> list[int]:
    if count == 1:
        return [total // 2]
    return [int(i) for i in np.rint(np.linspace(0, total - 1, count)).astype(int)]


class MatterSimulation:
    """A material world stepped by a thread, like `viewer/sim.py`. No compile or thread start in `__init__`."""

    def __init__(self, config: MatterSimConfig, *, chem=None, brain=None, history_len: int = 2000):
        """Store the config and catalog. No JAX compilation and no thread start here."""
        self._config = config
        self._chem = chem if chem is not None else compile_catalog(config.catalog_dir)
        self._brain = brain if brain is not None else GrowingBrain(matter_brain_config())
        self._world_cfg = WorldConfig(
            grid=Config(config.size_x, config.size_y, config.size_z),
            max_agents=config.num_agents,
            physics_ticks=config.physics_ticks,
        )
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._paused = False
        self._steps_per_tick = _check_int(config.steps_per_tick, 1, MAX_STEPS_PER_TICK, "steps_per_tick")
        self._max_tps = _check_tps(config.max_tps)
        self._seed = _check_int(config.seed, 0, MAX_SEED, "seed")
        self._reset_seed: int | None = None
        self._stop = False
        self._status = "starting"
        self._error: str | None = None
        self._step = self._tick = self._epoch = self._control_gen = self._pending_steps = 0
        self._sps = 0.0
        self._version = 0  # snapshot version, bumped on each publish
        self._snapshot_json = b""
        self._history: deque[dict] = deque(maxlen=history_len)
        self._state = self._genomes = self._step_fn = None
        self._compiled = False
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
            elif action == "resume":
                self._paused = False
                self._pending_steps = 0
            elif action == "step":
                self._paused = True
                self._pending_steps += 1
            elif action == "reset":
                self._reset_seed = _check_int(cmd.get("seed", self._seed), 0, MAX_SEED, "seed")
            elif action == "set":
                steps = (
                    _check_int(cmd["steps_per_tick"], 1, MAX_STEPS_PER_TICK, "steps_per_tick")
                    if "steps_per_tick" in cmd
                    else None
                )
                tps = _check_tps(cmd["max_tps"]) if "max_tps" in cmd else None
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
            "physics_ticks": int(cfg.physics_ticks),
            "num_agents": int(cfg.num_agents),
            "seed": int(cfg.seed),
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
        seed = _check_int(self._seed if seed is None else seed, 0, MAX_SEED, "seed")
        cells, candidates = build_demo_cells(self._world_cfg.grid, self._chem, seed)
        spawn_pos = None
        if candidates is not None and len(candidates) >= self._config.num_agents:
            picks = _even_picks(self._config.num_agents, len(candidates))
            spawn_pos = candidates[picks]
        state = init_world(
            self._world_cfg, self._chem, self._brain, jax.random.PRNGKey(seed), spawn_pos=spawn_pos, cells=cells
        )
        if callable(getattr(self._brain, "init", None)):
            genomes = make_random_genomes(self._brain, self._config.num_agents, seed)
        else:  # a stub brain without init ignores its genome entries
            genomes = jnp.zeros((self._config.num_agents,), jnp.float32)
        with self._lock:
            self._state = state
            self._genomes = genomes
            self._seed = seed
            self._error = None
            self._history.clear()
            self._epoch += 1
        self._publish(state, None)

    def _ensure_step_fn(self):
        if self._step_fn is None:
            chem, brain, cfg = self._chem, self._brain, self._world_cfg
            self._step_fn = jax.jit(lambda s, g: step_world(s, g, chem, brain, cfg))
        return self._step_fn

    def step_once(self) -> None:
        """Run one agent step synchronously and publish the new snapshot and metrics row."""
        if self._state is None:
            self.reset_state()
        started = time.perf_counter()
        new_state, metrics = self._ensure_step_fn()(self._state, self._genomes)
        self._state = new_state
        self._publish(new_state, jax.device_get(metrics))
        rate = 1.0 / max(time.perf_counter() - started, 1e-6)
        with self._lock:
            self._compiled = True
            self._sps = 0.8 * self._sps + 0.2 * rate if self._sps else rate

    def _publish(self, state, metrics: dict | None) -> None:
        payload = render.encode_snapshot(state, self._chem)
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
                    self._status = "running" if self._compiled else "compiling"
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
