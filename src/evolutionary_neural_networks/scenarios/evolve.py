"""One evolution step over a batched genome pytree.

`evolve_population` reduces a population to its best genomes: the top
`elites` by fitness pass through unchanged, and every remaining slot
is a mutated child of a randomly picked elite. The genome pytree
carries the population on its first axis, so the same code drives a
plain float array in tests and a `GrowingBrain` genome pytree in the
Gate 5 speed script.

The default mutation adds normal noise of size `mut_std` to every
leaf, with one key per leaf. That is the same mutation as
`brains.mutate.growing_mutator`, written here so this package does not pull in the
arena-coupled search module. Callers whose genomes carry structure
that plain noise would damage, such as binary masks, pass their own
`mutate_fn` with the same `(key, genome, std)` shape.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _mutate(rng, params, std: float):
    """Return `params` plus normal noise of size `std` on every leaf."""
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(rng, len(leaves))
    noisy = [x + jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    return jax.tree.unflatten(treedef, noisy)


def _take(params, idx):
    """Return the rows `idx` of every leaf of a batched genome pytree."""
    return jax.tree.map(lambda x: x[idx], params)


def evolve_population(genomes, fitness, key, elites: int, mut_std: float, mutate_fn=None):
    """Keep the top `elites` genomes unchanged and mutate children for the rest.

    `fitness` holds one score per genome, shape `(pop,)`, higher is
    better. Ties keep the earlier population index first, so the
    result is deterministic for a given key. Parents for children are
    drawn uniformly from the elites.
    """
    mutate = _mutate if mutate_fn is None else mutate_fn
    pop = int(jax.tree.leaves(genomes)[0].shape[0])
    if not 0 < elites <= pop:
        raise ValueError(f"elites must be from 1 to the population size {pop}, not {elites}")
    fitness = jnp.asarray(fitness)
    if fitness.shape != (pop,):
        raise ValueError(f"fitness shape {fitness.shape} is not ({pop},)")
    order = jnp.argsort(-fitness, stable=True)
    elite_pop = _take(genomes, order[:elites])
    n_kids = pop - elites
    if n_kids == 0:
        return elite_pop
    pick_key, mut_key = jax.random.split(key, 2)
    parents = jax.random.randint(pick_key, (n_kids,), 0, elites)
    parent_pop = _take(elite_pop, parents)
    kids = jax.vmap(lambda k, p: mutate(k, p, mut_std))(jax.random.split(mut_key, n_kids), parent_pop)
    return jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), elite_pop, kids)
