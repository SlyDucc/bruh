"""Roll out a batch of worlds in step chunks, compacting finished worlds and stopping once none are alive."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks, rate_cycle_period
from evolutionary_neural_networks.matter.world import WorldConfig, run_steps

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


def _place_chunk(full_worlds: int, active_orig: np.ndarray, chunk_arr):
    """Scatter active world outputs back to their original batch indices, leaving dead worlds at zero."""
    if len(active_orig) == full_worlds and chunk_arr.shape[0] == full_worlds:
        return chunk_arr
    out = jnp.zeros((full_worlds,) + chunk_arr.shape[1:], chunk_arr.dtype)
    return out.at[jnp.asarray(active_orig, jnp.int32)].set(chunk_arr[: len(active_orig)])


def _compact_batch(states, genomes, alive_world: np.ndarray, active_orig: np.ndarray, target: int):
    """Gather surviving worlds into a `target`-slot batch, padding spare slots with a dead world."""
    live_slots = np.flatnonzero(alive_world[: len(active_orig)])
    if len(live_slots) < target:
        dead_slot = int(np.flatnonzero(~alive_world)[0])
        pad = np.full(target - len(live_slots), dead_slot, dtype=np.int32)
        gather = np.concatenate([live_slots.astype(np.int32), pad])
    else:
        gather = live_slots.astype(np.int32)
    idx = jnp.asarray(gather, jnp.int32)
    return (
        jax.tree.map(lambda x: x[idx], states),
        jax.tree.map(lambda x: x[idx], genomes),
        active_orig[live_slots],
    )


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
    (`tests/python/scenarios/test_chunked_rollout.py`).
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
        foods, alives = [], []
        done, batch_size = 0, worlds
        active_orig = np.arange(worlds, dtype=np.int32)
        while done < self._steps:
            length = min(self._chunk, self._steps - done)
            run = self._executable(brain, length, done, states, genomes)
            states, metrics = run(states, genomes, jnp.asarray(done * self._cfg.physics_ticks, jnp.int32))
            foods.append(_place_chunk(worlds, active_orig, metrics["food_energy_gain"]))
            alives.append(_place_chunk(worlds, active_orig, metrics["alive"]))
            self.steps_run += batch_size * length
            done += length
            alive_world = np.asarray(states.bodies.alive.any(axis=1))
            live_count = int(alive_world[: len(active_orig)].sum())
            if live_count == 0:
                break
            if done < self._steps:
                target = _pick_bucket(live_count, batch_size, self._compact_sizes)
                if target < batch_size:
                    states, genomes, active_orig = _compact_batch(states, genomes, alive_world, active_orig, target)
                    batch_size = target
        self.steps_planned += worlds * self._steps
        if done < self._steps:
            foods.append(jnp.zeros((worlds, self._steps - done) + foods[0].shape[2:], foods[0].dtype))
            alives.append(jnp.zeros((worlds, self._steps - done) + alives[0].shape[2:], alives[0].dtype))
        food = jnp.concatenate(foods, axis=1).sum(axis=1)
        alive = jnp.concatenate(alives, axis=1).sum(axis=1)
        return np.asarray(food, dtype=np.float32), np.asarray(alive, dtype=np.float32)

    def _executable(self, brain, length: int, start_step: int, states, genomes):
        """Return the compiled chunk for this brain, length, schedule residue and input shapes.

        The cache keeps each brain beside its executable, so the brain stays alive and its `id` cannot pass to
        another brain that would then run this brain's compiled rollout.
        """
        # CPU branches are cheap. Trace one tick instead of unrolling the whole rate period.
        residue = _schedule_residue(self._cfg, start_step)
        shapes = tuple((leaf.shape, str(leaf.dtype)) for leaf in jax.tree.leaves((states, genomes)))
        key = (id(brain), length, residue, shapes)
        if key not in self._compiled:
            chem, cfg = self._chem, self._cfg

            def chunk(states, genomes, start_tick):
                def one(state, genome):
                    final, stacked = run_steps(
                        state, genome, chem, brain, cfg, length, rate_start_tick=start_tick, rate_start_mod=residue
                    )
                    return final, {"food_energy_gain": stacked["food_energy_gain"], "alive": stacked["alive"]}

                return jax.vmap(one)(states, genomes)

            started = time.perf_counter()
            start_tick = jnp.zeros((), jnp.int32)
            self._compiled[key] = (brain, jax.jit(chunk).lower(states, genomes, start_tick).compile())
            self.compile_s += time.perf_counter() - started
        return self._compiled[key][1]
