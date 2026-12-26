"""Roll out a batch of worlds in step chunks, compacting finished worlds and stopping once none are alive."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.world import WorldConfig, run_steps
from evolutionary_neural_networks.matter.world.rollout import _run_chunk
from sim.step import DEFAULT_PASS_RATES, pass_rates_for_ticks, rate_cycle_period

# About 20 host checks for a 4,000-step episode; each check waits for the chunk to finish.
CHUNK_STEPS = 200
# Bounded compaction targets for 64-world Stage 1 batches; caps extra compiles at two shapes.
DEFAULT_COMPACT_SIZES = (8, 32)


def _pick_bucket(live_count: int, current_batch: int, buckets: tuple[int, ...]) -> int:
    """Return the smallest configured bucket that holds `live_count` and shrinks `current_batch`."""
    for size in buckets:
        if live_count <= size < current_batch:
            return size
    return current_batch


@jax.jit(static_argnums=0)
def _place_chunk(full_worlds: int, original, metrics):
    """Drop padded slots without compiling a new scatter for each survivor count."""

    def place(values):
        out = jnp.zeros((full_worlds,) + values.shape[1:], values.dtype)
        return out.at[original].set(values, mode="drop")

    return jax.tree.map(place, metrics)


@jax.jit(donate_argnums=0)
def _write_chunk(episode, metrics, start):
    """Write into the episode's own buffers, keeping the time offset out of the compilation key."""
    return jax.tree.map(lambda dst, src: jax.lax.dynamic_update_slice_in_dim(dst, src, start, axis=1), episode, metrics)


def _record_chunk(episode, metrics, start: int, steps: int):
    """Leave the unplayed time slots zero so every early stop uses the same reduction shape."""
    if not episode:
        if metrics["alive"].shape[1] == steps:
            return metrics
        episode = jax.tree.map(lambda x: jnp.zeros((x.shape[0], steps, *x.shape[2:]), x.dtype), metrics)
    return _write_chunk(episode, metrics, start)


@jax.jit
def _gather_worlds(states, genomes, indices):
    """Submit one gather for the whole batch instead of dispatching each leaf from Python."""
    return jax.tree.map(lambda x: x[indices], (states, genomes))


def _compact_batch(states, genomes, alive_world: np.ndarray, original: np.ndarray, target: int, worlds: int):
    """Pad with a dead world and route its metrics past the end of the output."""
    live = np.flatnonzero(alive_world)
    indices = np.full(target, np.argmin(alive_world), dtype=np.int32)
    indices[: len(live)] = live
    destinations = np.full(target, worlds, dtype=np.int32)
    destinations[: len(live)] = original[live]
    states, genomes = _gather_worlds(states, genomes, indices)
    return states, genomes, destinations


def _schedule_residue(cfg: WorldConfig, start_step: int, backend: str | None = None) -> int | None:
    """Return the static rate-cycle residue on accelerators, or `None` to trace one tick on CPU."""
    active_backend = jax.default_backend() if backend is None else backend
    if not cfg.use_pass_rates or active_backend == "cpu":
        return None
    period = rate_cycle_period(pass_rates_for_ticks(cfg.physics_ticks))
    return (start_step * cfg.physics_ticks) % period


def chunk_length(steps: int, target: int = CHUNK_STEPS, period: int | None = None) -> int:
    """Return the chunk length: the largest multiple of the rate period up to `target` that divides `steps`.

    A multiple of the period gives every chunk start the same schedule residue, so all full chunks share one
    compiled rollout. When no such divisor exists, the last chunk is shorter and compiles once more.
    """
    step_period = rate_cycle_period(DEFAULT_PASS_RATES) if period is None else int(period)
    top = max(step_period, target - target % step_period)
    for length in range(top, 0, -step_period):
        if steps % length == 0:
            return min(length, steps)
    return min(top, steps)


class ChunkedRollout:
    """Run batched episodes chunk by chunk and return per-world `(food, alive steps)` sums.

    A dead body never revives and earns no food (`matter/agents/bodies.py`, `apply_body_effects`), so after
    every body of the batch is dead the remaining steps add only zeros. The sums pad those steps with zeros
    and reduce the same array shape as a full rollout, so they match it bit for bit
    (`tests/python/scenarios/runner/test_chunked_rollout.py`).
    """

    def __init__(
        self,
        chem,
        cfg: WorldConfig,
        steps: int,
        chunk_steps: int | None = None,
        compact_sizes: tuple[int, ...] = DEFAULT_COMPACT_SIZES,
    ):
        self._chem, self._cfg, self._steps = chem, cfg, int(steps)
        period = rate_cycle_period(pass_rates_for_ticks(cfg.physics_ticks))
        self._chunk = chunk_length(self._steps, period=period) if chunk_steps is None else int(chunk_steps)
        if self._steps > 0 and self._chunk <= 0:
            raise ValueError(f"chunk_steps must be positive, got {chunk_steps}")
        if any(int(size) <= 0 for size in compact_sizes):
            raise ValueError(f"compact_sizes must be positive, got {compact_sizes}")
        self._compact_sizes = tuple(sorted({int(size) for size in compact_sizes}))
        self._compiled: dict = {}
        self.compile_s = 0.0
        self.steps_run = 0
        self.steps_planned = 0

    def compiled_batch_sizes(self) -> list[int]:
        """Return the distinct leading batch sizes compiled so far."""
        return sorted({int(key[3][0][0][0]) for key in self._compiled})

    def take_stats(self) -> dict:
        """Return the compile time and step counts since the last call, then reset them."""
        stats = {"compile_s": self.compile_s, "steps_run": self.steps_run, "steps_planned": self.steps_planned}
        self.compile_s, self.steps_run, self.steps_planned = 0.0, 0, 0
        return stats

    def food_alive(self, brain, states, genomes) -> tuple[np.ndarray, np.ndarray]:
        """Return per-world food energy gains and alive-step counts, each of shape `(worlds, agents)`."""
        worlds = int(jax.tree.leaves(states)[0].shape[0])
        if self._steps <= 0:
            empty = np.zeros(states.bodies.alive.shape, np.float32)
            return empty, empty.copy()
        episode = {}
        done, batch_size = 0, worlds
        active_orig = np.arange(worlds, dtype=np.int32)
        while done < self._steps:
            length = min(self._chunk, self._steps - done)
            run = self._executable(brain, length, done, states, genomes)
            states, metrics = run(states, genomes, jnp.asarray(done * self._cfg.physics_ticks, jnp.int32))
            if batch_size < worlds:
                metrics = _place_chunk(worlds, active_orig, metrics)
            episode = _record_chunk(episode, metrics, done, self._steps)
            self.steps_run += batch_size * length
            done += length
            if done == self._steps:
                break
            alive_world = np.asarray(states.bodies.alive).any(axis=1)
            live_count = int(alive_world.sum())
            if live_count == 0:
                break
            target = _pick_bucket(live_count, batch_size, self._compact_sizes)
            if target < batch_size:
                states, genomes, active_orig = _compact_batch(states, genomes, alive_world, active_orig, target, worlds)
                batch_size = target
        self.steps_planned += worlds * self._steps
        food = episode["food_energy_gain"].sum(axis=1)
        alive = episode["alive"].sum(axis=1)
        return np.asarray(food, dtype=np.float32), np.asarray(alive, dtype=np.float32)

    def _program(self, brain, length: int, residue: int | None):
        """Return the uncompiled chunk `(states, genomes, start_tick) -> (states, metrics)` for a batch of worlds."""
        chem, cfg = self._chem, self._cfg
        run = _run_chunk if length <= CHUNK_STEPS else run_steps

        def chunk(states, genomes, start_tick):
            def one(state, genome):
                final, stacked = run(
                    state, genome, chem, brain, cfg, length, rate_start_tick=start_tick, rate_start_mod=residue
                )
                return final, {"food_energy_gain": stacked["food_energy_gain"], "alive": stacked["alive"]}

            return jax.vmap(one)(states, genomes)

        return chunk

    def _executable(self, brain, length: int, start_step: int, states, genomes):
        """Return the compiled chunk for this brain, length, schedule residue and input tree.

        The cache keeps each brain beside its executable, so the brain stays alive and its `id` cannot pass to
        another brain that would then run this brain's compiled rollout.
        """
        # CPU branches are cheap. Trace one tick instead of unrolling the whole rate period.
        residue = _schedule_residue(self._cfg, start_step)
        leaves, tree = jax.tree.flatten((states, genomes))
        # Dictionary keys can select different actions. Weak types change mixed-precision promotion.
        inputs = tuple((leaf.shape, leaf.dtype, getattr(leaf, "weak_type", False)) for leaf in leaves)
        key = (id(brain), length, residue, inputs, tree)
        if key not in self._compiled:
            chunk = self._program(brain, length, residue)
            started = time.perf_counter()
            start_tick = jnp.zeros((), jnp.int32)
            self._compiled[key] = (brain, jax.jit(chunk).lower(states, genomes, start_tick).compile())
            self.compile_s += time.perf_counter() - started
        return self._compiled[key][1]
