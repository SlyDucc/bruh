"""Runs a JaxLife world in a background thread and keeps the latest snapshot for the viewer.

JaxLife must be importable (`scripts/link_jaxlife.sh`). The world steps in compiled chunks of
`steps_per_tick` steps (`jax.lax.fori_loop` with a runtime count, so changing it does not recompile).
After each chunk the thread publishes a snapshot and one metrics row. The HTTP server reads them from
other threads, so all shared fields sit behind one lock.
"""

from __future__ import annotations

import json
import pathlib
import pickle
import threading
import time
import traceback
from collections import deque

import jax
import jax.numpy as jnp

from evolutionary_neural_networks import metrics as step_metrics
from evolutionary_neural_networks import snapshot
from evolutionary_neural_networks.viewer import encode
from evolutionary_neural_networks.world.config import DEFAULTS, jaxlife_config  # noqa: F401 - re-exported

# Per-step metrics from World.step that the viewer charts (mean over each chunk).
METRIC_KEYS = (
    "num_agents",
    "mean_energy",
    "average_age",
    "num_new_childs",
    "num_died",
    "main/kardashev_score_norm",
)

MAX_STEPS_PER_TICK = 4096
MAX_SEED = 2**32 - 1  # jax.random.PRNGKey overflows above the int64 range; keep seeds simple
# A tick runs in sub-chunks of at most this many steps, and a control command stops the tick between
# sub-chunks, so pause, step, reset, and speed changes act within about this many steps.
SUB_CHUNK = 8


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
        "brain_type": step_metrics.brain_types_of(a),
    }


class Simulation:
    """A JaxLife world stepped by a background thread. Public methods are safe to call from any thread."""

    def __init__(
        self,
        config: dict,
        steps_per_tick: int = 4,
        max_tps: float = 30.0,
        history_len: int = 5000,
        world=None,
        brain_types: tuple[str, ...] = ("lstm",),
        log_dir: str | pathlib.Path | None = None,
        initial_state=None,
        shares: dict[str, float] | None = None,
    ):
        """Optional arguments:

        world: a JaxLife World (default: a plain one from `config`). brain_types: names of its brain types.
        log_dir: write config.json, metrics.jsonl (one row per tick), and saved snapshots there.
        initial_state: a world state to start from (from snapshot.load) instead of a new world.
        shares: the MixedBrain shares (None for a plain brain), stored in snapshots so --load can rebuild the world.
        """
        from world.world import World  # JaxLife (vendor/jaxlife/src), see scripts/link_jaxlife.sh

        self.brain_types = tuple(brain_types)
        self._metric_keys = METRIC_KEYS + step_metrics.metric_keys(self.brain_types)
        self._initial = initial_state
        self._shares = dict(shares) if shares else None
        self._log_dir = pathlib.Path(log_dir) if log_dir else None
        self._log_file = None
        self._latest_state = None  # newest published world state (immutable arrays), for "save"

        self.config = config
        self._world = world if world is not None else World(config)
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
            elif action == "save":
                return {**self._status_locked(), "saved": str(self._save_locked())}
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
            "metrics": list(self._metric_keys),
            "max_steps_per_tick": MAX_STEPS_PER_TICK,
            "brain_types": list(self.brain_types),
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

    def _save_locked(self) -> pathlib.Path:
        """Writes the newest published world state to <log_dir>/snapshots/. Call with the lock held."""
        if self._log_dir is None:
            raise ValueError("saving needs a log directory (--log-dir)")
        if self._latest_state is None:
            raise ValueError("nothing to save yet")
        path = self._log_dir / "snapshots" / f"epoch{self._epoch}_step{self._step:08d}.pkl"
        meta = {"step": self._step, "seed": self._seed, "epoch": self._epoch}
        try:
            snapshot.save(path, self.config, self.brain_types, self._latest_state, meta, shares=self._shares)
        except (OSError, pickle.PicklingError, TypeError, AttributeError) as e:
            raise ValueError(f"save failed: {e}") from e
        return path

    def _log(self, row: dict) -> None:
        """Appends one JSON line to metrics.jsonl (simulation thread only)."""
        if self._log_dir is None:
            return
        if self._log_file is None:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            info = {
                "config": self.config,
                "brain_types": list(self.brain_types),
                "shares": self._shares,
                "time": time.time(),
            }
            (self._log_dir / "config.json").write_text(json.dumps(info, indent=1, default=str))
            self._log_file = open(self._log_dir / "metrics.jsonl", "a", buffering=1)  # noqa: SIM115
        self._log_file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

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

        num_types = len(self.brain_types)

        def body(_, carry):
            prev, sums, counts = carry
            world_state, metrics = self._world.step(prev, None)
            base = jnp.stack([jnp.asarray(metrics[k], jnp.float32) for k in METRIC_KEYS])
            vals = jnp.concatenate([base, step_metrics.step_metrics(prev, world_state, metrics, num_types)])
            ok = jnp.isfinite(vals)
            return world_state, sums + jnp.where(ok, vals, 0.0), counts + ok

        zeros = jnp.zeros(len(self._metric_keys), jnp.float32)
        world_state, sums, counts = jax.lax.fori_loop(0, n, body, (world_state, zeros, zeros))
        means = jnp.where(counts > 0, sums / jnp.maximum(counts, 1.0), jnp.nan)
        return world_state, {k: means[i] for i, k in enumerate(self._metric_keys)}

    def _run_tick(self, world_state, n: int, gen: int):
        """Runs up to n steps in sub-chunks; stops early if a control command arrives.

        Returns the new state, the step-weighted mean of each metric over the tick, and the steps done.
        """
        sums = dict.fromkeys(self._metric_keys, 0.0)
        weights = dict.fromkeys(self._metric_keys, 0)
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
        means = {key: sums[key] / weights[key] if weights[key] else float("nan") for key in self._metric_keys}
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
            self._latest_state = world_state
            epoch = self._epoch
            if row is not None:
                self._history.append(row)
        if row is not None:
            self._log({**row, "epoch": epoch})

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
            if self._initial is not None:
                world_state = jax.device_put(self._initial)
                self._initial = None
            else:
                world_state = self._initial_state(self.config["INIT_RNG"])
            self._log({"event": "start", "step": int(world_state.t), "seed": self._seed})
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
                    self._log({"event": "reset", "seed": seed, "epoch": self._epoch})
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
