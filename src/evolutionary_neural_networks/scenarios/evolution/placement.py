"""Draw the ADR 0026 random placement: the population order of a generation and the spawn slot order of a world."""

from __future__ import annotations

import numpy as np

from evolutionary_neural_networks.scenarios.stage_common import grouped
from evolutionary_neural_networks.tensors import tree_leaves, tree_map

# Stream tags keep the two draws independent of each other and of other uses of the run seed.
_POPULATION_STREAM = 26_001
_SLOT_STREAM = 26_002

__all__ = ["placed_episode", "population_order", "restore_order", "slot_order"]


def _entropy(*values: int) -> list[int]:
    """Return seed words for NumPy, which accepts no negative value: a negative seed keeps its 64-bit pattern."""
    return [int(value) & 0xFFFF_FFFF_FFFF_FFFF for value in values]


def population_order(run_seed: int, gen: int, pop: int) -> np.ndarray:
    """Return the permutation that places genome `order[j]` at world position `j` in generation `gen`."""
    return np.random.default_rng(_entropy(_POPULATION_STREAM, run_seed, gen)).permutation(int(pop))


def slot_order(run_seed: int, gen: int, world_seed: int, agents: int) -> np.ndarray:
    """Return the permutation that gives agent slot `k` the spawn cell `order[k]` in one world seed."""
    rng = np.random.default_rng(_entropy(_SLOT_STREAM, run_seed, gen, world_seed))
    return rng.permutation(int(agents))


def restore_order(placed: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Undo `population_order` on the last axis: move the value at position `j` back to genome `order[j]`."""
    restored = np.empty_like(placed)
    restored[..., order] = placed
    return restored


def placed_episode(evaluator, brain, genomes, pairs, *, run_seed: int, gen: int, agents: int, indices=None, **options):
    """Shuffle genomes and slots, then return each result in population or supplied subset order."""
    count = len(indices) if indices is not None else tree_leaves(genomes)[0].shape[0]
    order = population_order(run_seed, gen, count)
    assigned = order if indices is None else indices[order]
    placed = tree_map(lambda x: x[assigned], genomes)
    slots = [slot_order(run_seed, gen, seed, agents) for seed, _key in pairs]
    results = evaluator.episode(brain, grouped(placed, count // agents, agents), pairs, slot_orders=slots, **options)
    return tuple(restore_order(x.reshape(len(pairs), count), order).reshape(x.shape) for x in results)
