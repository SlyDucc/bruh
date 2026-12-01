"""Direct selection in the food-v1 arena: each genome gets its own fitness, the food it eats alone.

In the open world, selection is indirect: an agent has children if it gets enough energy, among 16 to 40 agents
where luck counts for much. Here each genome of one brain type runs alone in the arena on several seeds, and its
fitness is the mean food it eats. Each generation keeps the best `elites` genomes unchanged and fills the rest of
the population with their mutated children (the same mutation as a birth in JaxLife: normal noise of size
`mut_std` on every parameter). The training seeds are new in each generation and never the benchmark seeds, so
a genome cannot learn one map, and an elite that was lucky once does not stay.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.bench.arena import BENCHMARK, SEED_OFFSET, STEPS, Arena
from evolutionary_neural_networks.brains.actions import mask_actions

VAL_SEED_START = 100_000  # progress scores during a search; held-out benchmark seeds are 0..bench_seeds-1
TRAIN_SEED_START = 1_000_000  # arena keys are SEED_OFFSET + seed; disjoint from benchmark and validation seeds
TRAIN_SEED_STRIDE = 1_000_000  # disjoint training-seed block per --seed
TRAIN_SEED_BLOCKS = 2_000  # fits inside signed int32 together with SEED_OFFSET


def mutate(rng, params, std: float):
    """params + normal noise of size std on every leaf, with one key for each leaf (as JaxLife's mutate)."""
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(rng, len(leaves))
    noisy = [x + jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    return jax.tree.unflatten(treedef, noisy)


def mutator(brain: str, config: dict):
    """Brain-specific `(rng, params, std) -> params` mutation hook (keeps masks intact for `growing`)."""
    if brain == "growing":
        from evolutionary_neural_networks.brains.growing import mutate_growing

        p_add_c = float(config.get("GROW_MUT_ADD_CONN", 0.25))
        p_del_c = float(config.get("GROW_MUT_DEL_CONN", 0.15))

        def _mut(rng, params, std: float):
            return mutate_growing(rng, params, std, p_add_conn=p_add_c, p_del_conn=p_del_c)

        return _mut
    return mutate


def run_only(net, brain: str) -> None:
    """Makes a MixedBrain run only `brain`, for worlds where every agent has that type.

    MixedBrain runs every brain type and keeps the action of each agent's own type. The other brains keep their
    carry. The carry keys are the same as before, so the chosen brain acts exactly as in the full MixedBrain.
    """

    def apply(genome, carry, obs):
        action, own = net.brains[brain].apply(genome["params"][brain], carry[brain], obs)
        if net.allowed_actions is not None:
            action = mask_actions(action, net.allowed_actions)
        return action, {**carry, brain: own}

    net.apply = apply


def take(params, idx):
    """The rows `idx` of every leaf (a population of genomes has the genome index first)."""
    return jax.tree.map(lambda x: x[idx], params)


def rows(params) -> int:
    return jax.tree.leaves(params)[0].shape[0]


@dataclasses.dataclass
class Generation:
    params: dict  # the new population, elites first, in fitness order
    fitness: np.ndarray  # the fitness of the population that was scored, in its own order
    order: np.ndarray  # the indexes of that population, best first


class ArenaSearch:
    """Evolves the parameters of one brain type by their food in the arena."""

    def __init__(
        self, source_config: dict, brain: str, steps: int = STEPS, batch: int = 2048, benchmark: str = BENCHMARK
    ):
        self.brain = brain
        self._arena = Arena(source_config, (brain,), steps=steps, benchmark=benchmark)
        run_only(self._arena.net, brain)  # every arena agent has this type
        self.template = self._arena.template(jax.random.PRNGKey(0))
        self.batch = batch
        self.mutate_fn = mutator(brain, self._arena.config)
        brain_type = jnp.int32(self._arena.names.index(brain))
        others = {k: v for k, v in self.template["params"].items() if k != brain}

        def food_of(params, key):
            genome = {"type": brain_type, "params": {**others, brain: params}}
            return self._arena._run_one(genome, key)[0]

        self._food = jax.jit(jax.vmap(food_of))
        self._fresh = jax.jit(jax.vmap(lambda k: self._arena.template(k)["params"][brain]))

    def fresh(self, rng, n: int):
        """n new random genomes of the brain type."""
        return self._fresh(jax.random.split(rng, n))

    def food(self, params, seeds: list[int]) -> np.ndarray:
        """The food that each genome eats on each seed: shape (genomes, seeds)."""
        g = rows(params)
        gi = np.repeat(np.arange(g), len(seeds))
        si = np.tile(np.asarray(seeds), g)
        out = []
        for start in range(0, len(gi), self.batch):
            idx = np.arange(start, min(start + self.batch, len(gi)))
            pad = np.concatenate([idx, np.full(self.batch - len(idx), idx[-1])])  # one compiled shape
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(si[pad] + SEED_OFFSET))
            out.append(np.asarray(jax.device_get(self._food(take(params, jnp.asarray(gi[pad])), keys)))[: len(idx)])
        return np.concatenate(out).astype(np.float64).reshape(g, len(seeds))

    def step(self, rng, params, seeds: list[int], elites: int, mut_std: float) -> Generation:
        """Scores the population on `seeds`, then makes the next one: the elites and their mutated children."""
        n = rows(params)
        if not 0 < elites <= n:
            raise ValueError(f"elites must be from 1 to the population size {n}, not {elites}")
        fitness = self.food(params, seeds).mean(axis=1)
        rng_tie, rng_pick, rng_mut = jax.random.split(rng, 3)
        # Break fitness ties randomly so earlier-indexed elites do not stay locked in on ties (e.g. fitness == 0).
        order = np.lexsort((np.asarray(jax.random.uniform(rng_tie, (n,))), -fitness))
        best = take(params, jnp.asarray(order[:elites]))
        parents = jax.random.randint(rng_pick, (n - elites,), 0, elites)
        kids = jax.vmap(self.mutate_fn, in_axes=(0, 0, None))(
            jax.random.split(rng_mut, n - elites), take(best, parents), mut_std
        )
        new = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), best, kids)
        return Generation(new, fitness, order)


def train_seed_start(run_seed: int = 0) -> int:
    """First training seed for a new search with `run_seed`; stays inside signed int32 with SEED_OFFSET."""
    return TRAIN_SEED_START + (int(run_seed) % TRAIN_SEED_BLOCKS) * TRAIN_SEED_STRIDE


def train_seeds(start: int, count: int) -> list[int]:
    """`count` consecutive training seeds starting at `start`."""
    return list(range(start, start + count))
