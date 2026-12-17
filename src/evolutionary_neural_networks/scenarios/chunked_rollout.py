"""Roll out a batch of worlds in step chunks, and stop once no body in the batch is alive."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, rate_cycle_period
from evolutionary_neural_networks.matter.world import WorldConfig, run_steps

# About 20 host checks for a 4,000-step episode; each check waits for the chunk to finish.
CHUNK_STEPS = 200


def chunk_length(steps: int, target: int = CHUNK_STEPS) -> int:
    """Return the chunk length: the largest multiple of the rate period up to `target` that divides `steps`.

    A multiple of the period gives every chunk start the same schedule residue, so all full chunks share one
    compiled rollout. When no such divisor exists, the last chunk is shorter and compiles once more.
    """
    period = rate_cycle_period(DEFAULT_PASS_RATES)
    top = max(period, target - target % period)
    for length in range(top, 0, -period):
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

    def __init__(self, chem, cfg: WorldConfig, steps: int, chunk_steps: int | None = None):
        self._chem, self._cfg, self._steps = chem, cfg, int(steps)
        self._chunk = chunk_length(self._steps) if chunk_steps is None else int(chunk_steps)
        if self._steps > 0 and self._chunk <= 0:
            raise ValueError(f"chunk_steps must be positive, got {chunk_steps}")
        self._compiled: dict = {}
        self.compile_s = 0.0
        self.steps_run = 0
        self.steps_planned = 0

    def take_stats(self) -> dict:
        """Return the compile time and step counts since the last call, then reset them."""
        stats = {"compile_s": self.compile_s, "steps_run": self.steps_run, "steps_planned": self.steps_planned}
        self.compile_s, self.steps_run, self.steps_planned = 0.0, 0, 0
        return stats

    def food_alive(self, brain, states, genomes) -> tuple[np.ndarray, np.ndarray]:
        """Return per-world food sums and alive-step counts, each of shape `(worlds, agents)`."""
        worlds = int(jax.tree.leaves(states)[0].shape[0])
        if self._steps <= 0:
            empty = np.zeros(states.bodies.alive.shape, np.float32)
            return empty, empty.copy()
        foods, alives = [], []
        done = 0
        while done < self._steps:
            length = min(self._chunk, self._steps - done)
            run = self._executable(brain, length, done, states, genomes)
            states, metrics = run(states, genomes, jnp.asarray(done * self._cfg.physics_ticks, jnp.int32))
            foods.append(metrics["food_eaten"])
            alives.append(metrics["alive"])
            done += length
            if not bool(states.bodies.alive.any()):
                break
        self.steps_run += worlds * done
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
        residue = (start_step * self._cfg.physics_ticks) % rate_cycle_period(DEFAULT_PASS_RATES)
        shapes = tuple((leaf.shape, str(leaf.dtype)) for leaf in jax.tree.leaves((states, genomes)))
        key = (id(brain), length, residue, shapes)
        if key not in self._compiled:
            chem, cfg = self._chem, self._cfg

            def chunk(states, genomes, start_tick):
                def one(state, genome):
                    final, stacked = run_steps(
                        state, genome, chem, brain, cfg, length, rate_start_tick=start_tick, rate_start_mod=residue
                    )
                    return final, {"food_eaten": stacked["food_eaten"], "alive": stacked["alive"]}

                return jax.vmap(one)(states, genomes)

            started = time.perf_counter()
            start_tick = jnp.zeros((), jnp.int32)
            self._compiled[key] = (brain, jax.jit(chunk).lower(states, genomes, start_tick).compile())
            self.compile_s += time.perf_counter() - started
        return self._compiled[key][1]
