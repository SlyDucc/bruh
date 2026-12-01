"""Runs a JaxLife world in a background thread and keeps the latest snapshot for the viewer.

JaxLife must be importable (`scripts/link_jaxlife.sh`). The world steps in compiled chunks of
`steps_per_tick` steps (`jax.lax.fori_loop` with a runtime count, so changing it does not recompile).
After each chunk the thread publishes a snapshot and one metrics row. The HTTP server reads them from
other threads, so all shared fields sit behind one lock.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from collections import deque

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.viewer import encode

# Per-step metrics from World.step that the viewer charts (mean over each chunk).
METRIC_KEYS = (
    "num_agents",
    "mean_energy",
    "average_age",
    "num_new_childs",
    "num_died",
    "main/kardashev_score_norm",
)

# Defaults of the argparse options in vendor/jaxlife/src/main.py.
DEFAULTS = {
    "seed": 42,
    "num_agents": 128,
    "num_bots": 32,
    "cell_size": 8,
    "map_size": 128,
    "terrain_alpha": 0.005,
    "max_terrain_energy": 8,
    "hsize": 64,
    "brain": "lstm_brain",
    "terrain_init": "perlin",
    "eat_rate": 0.2,
    "terrain_mod_cost": 0.001,
    "mut_std": 0.01,
    "max_terrain_move_cost": 4,
    "max_terrain_push_cost": 4,
    "max_terrain_energy_gain": 1,
    "max_terrain_message_cost": 0.25,
    "max_terrain_reproduce_cost": 1,
    "weather_change_speed": 0.001,
    "perlin_res": 4,
    "hit_cost": 0.4,
    "hit_steal_fraction": 0.0,
    "hit_strength": 1.0,
    "max_reproduce_cost": 32.0,
}

MAX_STEPS_PER_TICK = 4096
MAX_SEED = 2**32 - 1  # jax.random.PRNGKey overflows above the int64 range; keep seeds simple
# A tick runs in sub-chunks of at most this many steps, and a control command stops the tick between
# sub-chunks, so pause, step, reset, and speed changes act within about this many steps.
SUB_CHUNK = 8


def jaxlife_config(**overrides) -> dict:
    """Builds the JaxLife config dict the same way main.py does, from its option names (snake_case)."""
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown JaxLife options: {sorted(unknown)}")
    a = {**DEFAULTS, **overrides}
    return {
        "NUM_AGENTS": a["num_agents"],
        "MIN_AGENTS": a["num_agents"] // 4,
        "MAP_SIZE": a["map_size"],
        "AGENT_NUM_VIEW_AGENTS": a["num_agents"] // 8,
        "AGENT_NUM_VIEW_BOTS": 2,
        "CELL_SIZE": a["cell_size"],
        "TERRAIN_VIEW_RANGE": 4,
        "ACTION_REP_SIZE": 11,
        "FLATTEN_GRID_OBS": True,
        "INITIAL_ENERGY": 32.0,
        "LIFE_COST": 0.25,
        "AGE_COST": 256.0,
        "MOVE_COST": 0.5,
        "MOVE_SPEED": 0.5,
        "PUSH_COST": 0.25,
        "PUSH_SPEED": 1.0,
        "EAT_COST": 0.1,
        "AGE_SPEED": 1.0,
        "MESSAGE_COST": 0.0,
        "MAX_REPRODUCE_COST": a["max_reproduce_cost"],
        "REPRODUCE_FACTOR": 2,
        "HIT_STEAL_FRACTION": a["hit_steal_fraction"],
        "HIT_STRENGTH": a["hit_strength"],
        "HIT_COST": a["hit_cost"],
        "HIT_DISTANCE_DECAY": 0.5,
        "MUTATION_STD": a["mut_std"],
        "HSIZE": a["hsize"],
        "ID_SIZE": 8,
        "EAT_RATE": a["eat_rate"],
        "IMG_SIZE_H": 512,
        "IMG_SIZE_W": 512,
        "FPS": 8,
        "AGENT_RADIUS": 4,
        "BOT_RADIUS": 8,
        "ACT_TERRAIN_ENERGY_GAIN": 0.1,
        "ACT_TERRAIN_MOVE_COST": 0.1,
        "ACT_TERRAIN_PUSH_COST": 0.1,
        "ACT_TERRAIN_MESSSAGE_COST": 0.1,  # sic, JaxLife's key
        "ACT_TERRAIN_REPRODUCE_COST": 0.1,
        "MAX_TERRAIN_ENERGY": a["max_terrain_energy"],
        "MAX_TERRAIN_MOVE_COST": a["max_terrain_move_cost"],
        "MAX_TERRAIN_PUSH_COST": a["max_terrain_push_cost"],
        "MAX_TERRAIN_ENERGY_GAIN": a["max_terrain_energy_gain"],
        "MAX_TERRAIN_MESSAGE_COST": a["max_terrain_message_cost"],
        "MAX_TERRAIN_REPRODUCE_COST": a["max_terrain_reproduce_cost"],
        "PERLIN_RES": a["perlin_res"],
        "WEATHER_CHANGE_SPEED": a["weather_change_speed"],
        "TERRAIN_ALPHA": a["terrain_alpha"],
        "TERRAIN_GAIN_SCALING": 1.5,
        "ONLY_RESET_WHEN_NO_AGENTS": True,
        "BRAIN": a["brain"],
        "TERRAIN_INIT": a["terrain_init"],
        "TERRAIN_MOD_COST": a["terrain_mod_cost"],
        "TERRAIN_PERIOD": 182.5,
        "INIT_RNG": a["seed"],
        "NUM_BOTS": a["num_bots"],
        "BOT_NUM_VIEW_AGENTS": 4,
        "BOT_NUM_VIEW_BOTS": 4,
        "BOT_BRAIN": "complex_program_brain",
        "BOT_INITIAL_ENERGY": 64.0,
        "MESSAGE_SIZE": 16,
        "BOT_MEMORY_SIZE": 16,
        "BOT_PROGRAM_SIZE": 16,
        "BOT_STEP_RATIO": 4,
        "IGNORE_AGENT_UPDATE": False,
        # The viewer takes its own snapshots; keeping every world state would only use memory.
        "RETURN_WORLD_STATE": False,
    }


def _extract(world_state) -> dict:
    """The small part of the world state that the page draws."""
    a, b, t = world_state.agent_states, world_state.bot_states, world_state.terrain
    return {
        "t": world_state.t,
        "alive": a.alive,
        "agent_x": a.pos_x,
        "agent_y": a.pos_y,
        "energy": a.energy,
        "age": a.age,
        "last_action": a.last_action,
        "bot_alive": b.alive,
        "bot_x": b.pos_x,
        "bot_y": b.pos_y,
        "bot_energy": b.energy,
        "terrain": {name: getattr(t, name) for name in encode.LAYERS},
    }


class Simulation:
    """A JaxLife world stepped by a background thread. Public methods are safe to call from any thread."""

    def __init__(self, config: dict, steps_per_tick: int = 4, max_tps: float = 30.0, history_len: int = 5000):
        from world.world import World  # JaxLife (vendor/jaxlife/src), see scripts/link_jaxlife.sh

        self.config = config
        self._world = World(config)
        # The step count is a runtime value, so changing steps_per_tick does not recompile.
        self._run_chunk = jax.jit(self._chunk)
        self._snapshot = jax.jit(_extract)
        self._init = jax.jit(self._init_strong)  # compiled, so a reset takes milliseconds
        self._compiled = False

        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._paused = False
        self._pending_steps = 0
        self._steps_per_tick = self._check_steps(steps_per_tick)
        self._reset_seed: int | None = None
        self._control_gen = 0  # counts control commands
        self._seed = config["INIT_RNG"]  # seed of the current world
        self._stop = False
        self._max_tps = max_tps
        self._status = "starting"
        self._error: str | None = None
        self._step = 0
        self._epoch = 0  # goes up on each reset, so the page knows to drop its history
        self._sps = 0.0  # world steps per second of compute (moving average)
        self._version = 0
        self._snapshot_json = b""
        self._history: deque[dict] = deque(maxlen=history_len)
        self._thread = threading.Thread(target=self._loop, name="jaxlife-sim", daemon=True)

    # ----- control (any thread) -----

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        with self._wake:
            self._stop = True
            self._wake.notify_all()
        self._thread.join(timeout)

    def control(self, cmd: dict) -> dict:
        """Applies one command from the page: pause, resume, step, reset (optional seed), or set steps_per_tick."""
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
                seed = cmd.get("seed", self._seed)
                if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= MAX_SEED:
                    raise ValueError(f"seed must be an integer from 0 to {MAX_SEED}")
                self._reset_seed = seed
            elif action == "set":
                self._steps_per_tick = self._check_steps(cmd.get("steps_per_tick"))
            else:
                raise ValueError(f"unknown action: {action!r}")
            self._control_gen += 1  # tells a running tick to stop at its next sub-chunk
            self._wake.notify_all()
            return self._status_locked()

    # ----- reads (any thread) -----

    def info(self) -> dict:
        c = self.config
        return {
            "map_size": c["MAP_SIZE"],
            "cell_size": c["CELL_SIZE"],
            "world_size": c["MAP_SIZE"] * c["CELL_SIZE"],
            "num_agents": c["NUM_AGENTS"],
            "num_bots": c["NUM_BOTS"],
            "initial_energy": c["INITIAL_ENERGY"],
            "seed": c["INIT_RNG"],
            "layers": list(encode.LAYERS),
            "action_names": list(encode.ACTION_NAMES),
            "metrics": list(METRIC_KEYS),
            "max_steps_per_tick": MAX_STEPS_PER_TICK,
        }

    def status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def state(self, since_version: int = -1) -> tuple[int, bytes | None]:
        """Returns (version, JSON) of the latest snapshot, or (version, None) if the caller already has it."""
        with self._lock:
            if self._version == since_version or not self._snapshot_json:
                return self._version, None
            return self._version, self._snapshot_json

    def history(self, since_step: int = -1) -> list[dict]:
        with self._lock:
            return [row for row in self._history if row["step"] > since_step]

    # ----- simulation thread -----

    @staticmethod
    def _check_steps(n) -> int:
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_STEPS_PER_TICK:
            raise ValueError(f"steps_per_tick must be an integer from 1 to {MAX_STEPS_PER_TICK}")
        return n

    def _status_locked(self) -> dict:
        return {
            "status": self._status,
            "paused": self._paused,
            "step": self._step,
            "epoch": self._epoch,
            "seed": self._seed,
            "steps_per_tick": self._steps_per_tick,
            "steps_per_sec": round(self._sps, 1),
            "error": self._error,
        }

    def _chunk(self, world_state, n):
        """Runs n world steps (n is traced) and returns the mean of each metric, skipping NaN steps."""

        def body(_, carry):
            world_state, sums, counts = carry
            world_state, metrics = self._world.step(world_state, None)
            vals = jnp.stack([jnp.asarray(metrics[k], jnp.float32) for k in METRIC_KEYS])
            ok = jnp.isfinite(vals)
            return world_state, sums + jnp.where(ok, vals, 0.0), counts + ok

        zeros = jnp.zeros(len(METRIC_KEYS), jnp.float32)
        world_state, sums, counts = jax.lax.fori_loop(0, n, body, (world_state, zeros, zeros))
        means = jnp.where(counts > 0, sums / jnp.maximum(counts, 1.0), jnp.nan)
        return world_state, {k: means[i] for i, k in enumerate(METRIC_KEYS)}

    def _run_tick(self, world_state, n: int, gen: int):
        """Runs up to n steps in sub-chunks; stops early if a control command arrives.

        Returns the new state, the step-weighted mean of each metric over the tick, and the steps done.
        """
        sums = dict.fromkeys(METRIC_KEYS, 0.0)
        weights = dict.fromkeys(METRIC_KEYS, 0)
        done = 0
        while done < n:
            k = min(SUB_CHUNK, n - done)
            world_state, metrics = self._run_chunk(world_state, jnp.int32(k))
            for key, value in jax.device_get(metrics).items():
                if encode.finite(value) is not None:
                    sums[key] += float(value) * k
                    weights[key] += k
            done += k
            with self._lock:
                if self._control_gen != gen or self._stop:
                    break
        means = {key: sums[key] / weights[key] if weights[key] else float("nan") for key in METRIC_KEYS}
        return world_state, means, done

    def _publish(self, world_state, metrics: dict | None) -> None:
        host = jax.device_get(self._snapshot(world_state))
        payload = encode.snapshot_payload(host)
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        row = encode.metrics_row(payload["step"], jax.device_get(metrics)) if metrics is not None else None
        with self._lock:
            self._step = payload["step"]
            self._snapshot_json = data
            self._version += 1
            if row is not None:
                self._history.append(row)

    def _initial_state(self, seed: int):
        """A fresh world with every leaf a strongly typed array.

        World.initialize leaves t as a Python int and some leaves weakly typed. After one step they become
        strongly typed arrays, so without this the compiled chunk would compile again on its second call
        and after every reset.
        """
        return self._init(jax.random.PRNGKey(seed))

    def _init_strong(self, key):
        world_state = self._world.initialize(key)
        world_state = world_state.replace(t=jnp.int32(world_state.t))
        return jax.tree.map(lambda x: jax.lax.convert_element_type(jnp.asarray(x), jnp.asarray(x).dtype), world_state)

    def _loop(self) -> None:
        try:
            with self._lock:
                self._status = "initializing"
            world_state = self._initial_state(self.config["INIT_RNG"])
            self._publish(world_state, None)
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
                    world_state = self._initial_state(seed)
                    with self._lock:
                        self._history.clear()
                        self._epoch += 1
                        self._seed = seed
                    self._publish(world_state, None)
                    continue

                t0 = time.perf_counter()
                world_state, metrics, done = self._run_tick(world_state, n, gen)
                self._publish(world_state, metrics)
                dt = time.perf_counter() - t0
                if self._compiled:
                    sps = done / max(dt, 1e-6)
                    with self._lock:
                        self._sps = 0.8 * self._sps + 0.2 * sps if self._sps else sps
                self._compiled = True
                if self._max_tps > 0 and dt < 1.0 / self._max_tps:
                    with self._wake:  # any control command wakes this early
                        self._wake.wait(1.0 / self._max_tps - dt)
        except Exception:
            with self._lock:
                self._status = "error"
                self._error = traceback.format_exc(limit=5)
            raise
