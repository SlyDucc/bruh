"""Turn generation fitness into selection values and a checkpoint candidate: raw, or the ADR 0026 fitness memory."""

from __future__ import annotations

import math

import numpy as np

from evolutionary_neural_networks.tensors import as_numpy

SELECTION_MODES = ("generation", "memory")
DEFAULT_SELECTION = "generation"
MIN_CANDIDATE_SCORES = 3  # ADR 0026 rule 4: a checkpoint candidate has this many scores when any elite has
# Uncertainty penalty `mean - w/sqrt(count)` prevents 1-score lucky children from evicting proven elites (#253).
DEFAULT_LCB_WEIGHT = 0.15
# Above float32 energy-cost cancellation drift (~1e-4 over 4,000 steps) and well below catalog food (>= 20.0).
MIN_FORAGING_FOOD = 1e-2

__all__ = [
    "DEFAULT_LCB_WEIGHT",
    "DEFAULT_SELECTION",
    "MIN_CANDIDATE_SCORES",
    "MIN_FORAGING_FOOD",
    "SELECTION_MODES",
    "GenerationSelection",
    "MemorySelection",
    "finalist_fitness",
    "foraging_rank_inputs",
    "make_selection",
    "rank_scores",
    "top_genomes",
]


def foraging_rank_inputs(
    food: np.ndarray,
    alive: np.ndarray,
    survival_weight: float,
    min_food: float = MIN_FORAGING_FOOD,
) -> np.ndarray:
    """Gate survival credit on eating real food so passive zero-food statues cannot outrank movers under ranks."""
    food_arr = np.asarray(food, dtype=np.float64)
    alive_arr = np.asarray(alive, dtype=np.float64)
    return np.where(food_arr >= float(min_food), food_arr + float(survival_weight) * alive_arr, 0.0)


def top_genomes(fitness: np.ndarray, count: int) -> np.ndarray:
    """Return the indices of the `count` highest scores, best first. Ties keep the earlier index, as evolution does."""
    return np.argsort(-np.asarray(fitness), kind="stable")[:count]


def finalist_fitness(first: np.ndarray, second: np.ndarray, finalists: np.ndarray, seeds: tuple[int, int]):
    """Pool two scores of the finalists by their world counts, and rank every other genome below them.

    `first` has shape `(pop,)` and `second` has the scores of the genomes `finalists`, each a mean over the
    matching count in `seeds`. The other genomes keep their first score up to just below the worst finalist,
    because a lucky score on a few worlds must not displace a genome with more evidence.
    """
    before, after = seeds
    pooled = ((first[finalists] * before + second * after) / (before + after)).astype(np.float32)
    # Keep zero-score finalists ahead even on devices that flush subnormal values to zero.
    worst = pooled.min()
    tiny = np.finfo(np.float32).tiny
    ceiling = -tiny if abs(worst) < tiny else np.nextafter(worst, np.float32(-np.inf))
    fitness = np.minimum(first.astype(np.float32), ceiling)
    fitness[finalists] = pooled
    return fitness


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

    def candidate(self, values) -> tuple[int, dict, None]:
        """Return the genome with the highest fitness of the generation, no history fields, and no identity."""
        return int(np.argmax(as_numpy(values))), {}, None

    def snapshot(self) -> dict:
        return {}

    def restore(self, state: dict, pop: int) -> None:
        if state:
            raise ValueError("Unexpected selection memory for generation selection")

    def advance(self, elite_idx) -> None:
        """Keep nothing: the next generation scores every genome anew."""

    def population_identity(self) -> None:
        """Return no population identity because generation mode never tracks genome IDs."""
        return None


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

    def __init__(self, elites: int, lcb_weight: float = DEFAULT_LCB_WEIGHT):
        self._elites = int(elites)
        self._lcb_weight = float(lcb_weight)
        if not math.isfinite(self._lcb_weight) or self._lcb_weight < 0.0:
            raise ValueError(f"lcb_weight must be finite and 0 or more, got {lcb_weight}")
        # Empty until the first scores or a restored population.
        self._total = np.zeros(0, np.float64)
        self._count = np.zeros(0, np.int64)
        self._ids = np.zeros(0, np.int64)
        self._means: np.ndarray | None = None
        self._next_id = 0

    def observe(self, fitness, *, cost: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Add raw ranks to memory and subtract any layer cost from the lower confidence bound.

        All-tied generations (e.g. empty worlds where nobody eats) carry no ranking signal and do
        not increment memory counts, so zero-food elites cannot accumulate confidence against the
        first successful forager.
        """
        scores = as_numpy(fitness, np.float64)
        if not ((scores >= 0.0) & (scores <= 1.0)).all():
            raise ValueError("the memory selection mode needs rank scores from 0 to 1; the stage returned raw fitness")
        if not self._ids.size:
            self._total = np.zeros(scores.shape, np.float64)
            self._count = np.zeros(scores.shape, np.int64)
            self._ids = self._new_ids(len(scores))
        if scores.shape != self._total.shape:
            raise ValueError(f"fitness shape {scores.shape} is not {self._total.shape}")
        if float(scores.max()) > float(scores.min()):
            self._total += scores
            self._count += 1
        has_scores = self._count > 0
        safe_count = np.maximum(self._count, 1)
        means = np.where(has_scores, self._total / safe_count, 0.5)
        self._means = means
        penalty = self._lcb_weight / np.sqrt(safe_count)
        values = means - penalty
        if cost is not None:
            values -= cost
        values = values.astype(np.float32)
        counts = self._count[self.elite_order(values)]
        return values, {"elite_scores_mean": float(counts.mean()), "elite_age_max": int(counts.max())}

    def elite_order(self, values: np.ndarray) -> np.ndarray:
        """Return the elite indices for `values`, in the order `evolve_with_elites` keeps them."""
        return np.argsort(-values, kind="stable")[: self._elites]

    def candidate(self, values) -> tuple[int, dict, int]:
        """Return the checkpoint candidate for `values`, its history fields, and its identity (ADR 0026 rule 4).

        The candidate is the elite with the highest selection value among the elites with
        `MIN_CANDIDATE_SCORES` or more scores. If no elite has that many, all elites compete.
        The identity stays with a genome while it is an elite, so a caller can tell an
        unchanged candidate from a new one.
        """
        elites = self.elite_order(np.asarray(values))
        proven = elites[self._count[elites] >= MIN_CANDIDATE_SCORES]
        index = int(proven[0] if len(proven) else elites[0])
        mean = float(self._means[index]) if self._means is not None else float(values[index])
        row = {"candidate_score_mean": mean, "candidate_score_count": int(self._count[index])}
        return index, row, int(self._ids[index])

    def snapshot(self) -> dict:
        """Keep score history at host precision across a population restart."""
        return {"total": self._total.tolist(), "count": self._count.tolist()}

    def restore(self, state: dict, pop: int) -> None:
        """Assign fresh cache identities because validation caches are local to one run."""
        total = np.asarray(state.get("total"), dtype=np.float64)
        count = np.asarray(state.get("count"))
        if total.shape != (pop,) or count.shape != (pop,) or count.dtype.kind not in "iu":
            raise ValueError("Invalid population selection memory")
        if not np.all((total >= 0) & (total <= count)):
            raise ValueError("Invalid population selection scores")
        self._total, self._count = total, count
        self._ids = self._new_ids(pop)

    def _new_ids(self, count: int) -> np.ndarray:
        """Return `count` genome identities that no genome of this run has had."""
        self._next_id += count
        return np.arange(self._next_id - count, self._next_id)

    def population_identity(self) -> tuple[int, ...] | None:
        """Return the tuple of current genome identities so shared-world caches detect opponent changes."""
        return tuple(int(i) for i in self._ids) if self._ids.size else None

    def advance(self, elite_idx) -> None:
        """Carry the memory of the genomes at `elite_idx` to slots `0..elites-1`; empty the child slots."""
        elite_idx = as_numpy(elite_idx)
        kids = len(self._ids) - len(elite_idx)
        self._ids = np.concatenate([self._ids[elite_idx], self._new_ids(kids)])
        for name in ("_total", "_count"):
            old = getattr(self, name)
            new = np.zeros_like(old)
            new[: len(elite_idx)] = old[elite_idx]
            setattr(self, name, new)


def make_selection(
    mode: str, elites: int, lcb_weight: float = DEFAULT_LCB_WEIGHT
) -> GenerationSelection | MemorySelection:
    """Return the selection state for `mode`, one of `SELECTION_MODES`."""
    if mode == "generation":
        return GenerationSelection()
    if mode == "memory":
        return MemorySelection(elites, lcb_weight=lcb_weight)
    raise ValueError(f"unknown selection mode {mode!r}; choices: {', '.join(SELECTION_MODES)}")
