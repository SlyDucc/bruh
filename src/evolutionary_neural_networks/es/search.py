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

TRAIN_SEED_START = 1_000_000  # arena keys are SEED_OFFSET + seed; food-v1 uses seeds 0, 1, ..., so these differ


def mutate(rng, params, std: float):
    """params + normal noise of size std on every leaf, with one key for each leaf (as JaxLife's mutate)."""
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(rng, len(leaves))
    noisy = [x + jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    return jax.tree.unflatten(treedef, noisy)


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
        self.arena = Arena(source_config, (brain,), steps=steps, benchmark=benchmark)
        run_only(self.arena.net, brain)  # every arena agent has this type
        self.template = self.arena.template(jax.random.PRNGKey(0))
        self.batch = batch
        brain_type = jnp.int32(self.arena.names.index(brain))
        others = {k: v for k, v in self.template["params"].items() if k != brain}

        def food_of(params, key):
            genome = {"type": brain_type, "params": {**others, brain: params}}
            return self.arena._run_one(genome, key)[0]

        self._food = jax.jit(jax.vmap(food_of))
        self._fresh = jax.jit(jax.vmap(lambda k: self.arena.template(k)["params"][brain]))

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
        order = np.argsort(-fitness, kind="stable")
        best = take(params, jnp.asarray(order[:elites]))
        rng_pick, rng_mut = jax.random.split(rng)
        parents = jax.random.randint(rng_pick, (n - elites,), 0, elites)
        kids = jax.vmap(mutate, in_axes=(0, 0, None))(
            jax.random.split(rng_mut, n - elites), take(best, parents), mut_std
        )
        new = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), best, kids)
        return Generation(new, fitness, order)


def train_seeds(generation: int, per_generation: int) -> list[int]:
    """The arena seeds of one generation: new in each generation, never the food-v1 benchmark seeds."""
    start = TRAIN_SEED_START + generation * per_generation
    return list(range(start, start + per_generation))
