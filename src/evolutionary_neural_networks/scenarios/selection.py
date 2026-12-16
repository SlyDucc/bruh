"""Turn generation fitness into the values that selection sorts by: raw, or ADR 0026 rank scores with a memory."""

from __future__ import annotations

import numpy as np

SELECTION_MODES = ("generation", "memory")
DEFAULT_SELECTION = "generation"

__all__ = [
    "DEFAULT_SELECTION",
    "SELECTION_MODES",
    "GenerationSelection",
    "MemorySelection",
    "make_selection",
    "rank_scores",
]


def rank_scores(fitness_by_seed: np.ndarray) -> np.ndarray:
    """Return one score from 0 to 1 for each genome: its mean rank across the world seeds.

    `fitness_by_seed` has shape `(seeds, pop)`, higher is better. In each
    seed the lowest genome has rank 0 and the highest has rank `pop - 1`,
    and tied genomes share the mean of their ranks. The mean rank over
    the seeds is divided by `pop - 1`. A population of one scores 0.5.
    """
    fitness_by_seed = np.asarray(fitness_by_seed)
    if fitness_by_seed.ndim != 2:
        raise ValueError(f"fitness_by_seed must have shape (seeds, pop), not {fitness_by_seed.shape}")
    pop = fitness_by_seed.shape[1]
    if pop == 1:
        return np.full(1, 0.5)
    ranks = np.stack([_mean_ranks(row) for row in fitness_by_seed])
    return ranks.mean(axis=0) / (pop - 1)


def _mean_ranks(values: np.ndarray) -> np.ndarray:
    """Return the zero-based ascending rank of each value, with ties at the mean of their ranks."""
    _unique, group, sizes = np.unique(values, return_inverse=True, return_counts=True)
    first = np.cumsum(sizes) - sizes
    return (first + (sizes - 1) / 2.0)[group]


class GenerationSelection:
    """The default mode: the fitness of the current generation alone decides."""

    def observe(self, fitness) -> tuple[np.ndarray, dict]:
        """Return `fitness` unchanged as the selection values, and no history fields."""
        return fitness, {}

    def advance(self, elite_idx) -> None:
        """Keep nothing: the next generation scores every genome anew."""


class MemorySelection:
    """ADR 0026 rule 2: each genome keeps the sum and the count of its generation scores.

    The arrays follow the population order. `observe` adds one score to
    each genome and returns the mean scores, `advance` moves the memory
    of the kept elites to the first slots and gives the children an
    empty memory. A genome gets one score in each generation, so its
    score count is also its age in generations.

    The scores must be rank scores from 0 to 1 (`rank_scores`). Raw
    fitness from different worlds is not comparable, so a mean of raw
    fitness would bring the noise back; `observe` rejects it.
    """

    def __init__(self, elites: int):
        self._elites = int(elites)
        self._total: np.ndarray | None = None
        self._count: np.ndarray | None = None

    def observe(self, fitness) -> tuple[np.ndarray, dict]:
        """Add this generation's scores; return the mean scores and the elite history fields."""
        scores = np.asarray(fitness, np.float64)
        if not ((scores >= 0.0) & (scores <= 1.0)).all():
            raise ValueError("the memory selection mode needs rank scores from 0 to 1; the stage returned raw fitness")
        if self._total is None:
            self._total = np.zeros(scores.shape, np.float64)
            self._count = np.zeros(scores.shape, np.int64)
        if scores.shape != self._total.shape:
            raise ValueError(f"fitness shape {scores.shape} is not {self._total.shape}")
        self._total += scores
        self._count += 1
        means = (self._total / self._count).astype(np.float32)
        counts = self._count[self.elite_order(means)]
        return means, {"elite_scores_mean": float(counts.mean()), "elite_age_max": int(counts.max())}

    def elite_order(self, means: np.ndarray) -> np.ndarray:
        """Return the elite indices for `means`, in the order `evolve_with_elites` keeps them."""
        return np.argsort(-means, kind="stable")[: self._elites]

    def advance(self, elite_idx) -> None:
        """Carry the memory of the genomes at `elite_idx` to slots `0..elites-1`; empty the child slots."""
        elite_idx = np.asarray(elite_idx)
        for name in ("_total", "_count"):
            old = getattr(self, name)
            new = np.zeros_like(old)
            new[: len(elite_idx)] = old[elite_idx]
            setattr(self, name, new)


def make_selection(mode: str, elites: int) -> GenerationSelection | MemorySelection:
    """Return the selection state for `mode`, one of `SELECTION_MODES`."""
    if mode == "generation":
        return GenerationSelection()
    if mode == "memory":
        return MemorySelection(elites)
    raise ValueError(f"unknown selection mode {mode!r}; choices: {', '.join(SELECTION_MODES)}")
