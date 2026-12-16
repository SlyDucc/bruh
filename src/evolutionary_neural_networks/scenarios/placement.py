"""Draw the ADR 0026 random placement: the population order of a generation and the spawn slot order of a world."""

from __future__ import annotations

import numpy as np

# Stream tags keep the two draws independent of each other and of other uses of the run seed.
_POPULATION_STREAM = 26_001
_SLOT_STREAM = 26_002

__all__ = ["population_order", "restore_order", "slot_order"]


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
