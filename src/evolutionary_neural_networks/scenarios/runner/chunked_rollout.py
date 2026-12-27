"""Roll out a batch of worlds in step chunks, compacting finished worlds and stopping once none are alive."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.world import WorldConfig, run_steps
from evolutionary_neural_networks.sim_adapter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks, rate_cycle_period
from evolutionary_neural_networks.tensors import as_numpy, tree_map

# About 20 host checks for a 4,000-step episode. Each check waits for the chunk to finish.
CHUNK_STEPS = 200
DEFAULT_COMPACT_SIZES = (8, 32)


def _pick_bucket(live_count: int, current_batch: int, buckets: tuple[int, ...]) -> int:
    """Return the smallest configured bucket that holds `live_count` and shrinks `current_batch`."""
    for size in buckets:
        if live_count <= size < current_batch:
            return size
    return current_batch


def _compact_batch(states, genomes, alive_world: np.ndarray, original: torch.Tensor, target: int):
    """Keep survivors first, then pad the bucket with a dead world that earns no credit."""
    live = np.flatnonzero(alive_world)
    indices = np.full(target, np.argmin(alive_world), dtype=np.int64)
    indices[: len(live)] = live
    selected = torch.as_tensor(indices, device=original.device)
    states, genomes = tree_map(lambda x: x.index_select(0, selected), (states, genomes))
    return states, genomes, original.index_select(0, selected[: len(live)])


def _record_chunk(episode, metrics, original: torch.Tensor, start: int, steps: int):
    """Only survivors have a destination. Keep unplayed steps zero for a full-length reduction."""
    for name in ("food_energy_gain", "alive"):
        values = metrics[name]
        length = values.shape[1]
        if length == steps:
            episode[name] = values
            continue
        if start == 0:
            episode[name] = values.new_zeros((values.shape[0], steps, *values.shape[2:]))
        episode[name][:, start : start + length].index_copy_(0, original, values[: len(original)])


def chunk_length(steps: int, target: int = CHUNK_STEPS, period: int | None = None) -> int:
    """Prefer a whole number of physics periods that divides the episode, with a short tail if needed."""
    step_period = rate_cycle_period(DEFAULT_PASS_RATES) if period is None else int(period)
    top = max(step_period, target - target % step_period)
    for length in range(top, 0, -step_period):
        if steps % length == 0:
            return min(length, steps)
    return min(top, steps)


class ChunkedRollout:
    """Run batched episodes chunk by chunk and return per-world `(food, alive steps)` sums.

    Dead bodies earn no further credit, so empty worlds can stop early. The sums use the full time axis to keep
    the same reduction order as `run_steps` (tests/python/scenarios/runner/test_chunked_rollout.py).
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
        self.steps_run = 0
        self.steps_planned = 0

    def take_stats(self) -> dict:
        """Return the world-step counts since the last call, then reset them."""
        stats = {"steps_run": self.steps_run, "steps_planned": self.steps_planned}
        self.steps_run, self.steps_planned = 0, 0
        return stats

    def food_alive(self, brain, states, genomes) -> tuple[np.ndarray, np.ndarray]:
        """Return per-world food energy gains and alive-step counts, each of shape `(worlds, agents)`."""
        if self._steps <= 0:
            empty = np.zeros(states.bodies.alive.shape, np.float32)
            return empty, empty.copy()
        worlds = states.bodies.alive.shape[0]
        original = torch.arange(worlds, device=states.bodies.alive.device)
        episode = {}
        done, batch_size = 0, worlds
        while done < self._steps:
            length = min(self._chunk, self._steps - done)
            states, metrics = run_steps(
                states, genomes, self._chem, brain, self._cfg, length, rate_start_tick=done * self._cfg.physics_ticks
            )
            _record_chunk(episode, metrics, original, done, self._steps)
            self.steps_run += batch_size * length
            done += length
            if done == self._steps:
                break
            alive_world = as_numpy(states.bodies.alive.any(dim=1))
            live_count = int(alive_world.sum())
            if live_count == 0:
                break
            target = _pick_bucket(live_count, batch_size, self._compact_sizes)
            if target < batch_size:
                states, genomes, original = _compact_batch(states, genomes, alive_world, original, target)
                batch_size = target
        self.steps_planned += worlds * self._steps
        food = episode["food_energy_gain"].sum(dim=1)
        alive = episode["alive"].sum(dim=1)
        return as_numpy(food, dtype=np.float32), as_numpy(alive, dtype=np.float32)
