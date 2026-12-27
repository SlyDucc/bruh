"""One evolution step over a batched genome pytree.

`evolve_population` keeps the top `elites` by fitness unchanged and fills every remaining slot with a mutated child of
a randomly picked elite. The genome pytree carries the population on its first axis.

The default mutation adds normal noise of size `mut_std` to every leaf, with one key per leaf. Callers whose genomes
carry structure that plain noise would damage, such as binary masks, pass their own `mutate_fn` with the same `(key,
genome, std)` shape. `evolve_with_elites` also returns which genomes it kept, for callers that carry state for each
genome across generations (ADR 0026).
"""

from __future__ import annotations

import torch
from torch.utils._pytree import keystr, tree_flatten_with_path, tree_unflatten

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.tensors import tree_leaves, tree_map


def _mutate(key, params, std: float):
    """Return `params` plus normal noise of size `std` on every leaf."""
    leaves, layout = tree_flatten_with_path(params)
    # Archive keys are sorted. Give each field the same draw before and after a restart.
    paths = sorted((path for path, _ in leaves), key=keystr)
    keys = dict(zip(paths, rng.split(key, len(paths)), strict=True))
    noisy = [x + rng.normal(keys[path], x.shape) * std for path, x in leaves]
    return tree_unflatten(noisy, layout)


def _take(params, idx):
    """Return the rows `idx` of every leaf of a batched genome pytree."""
    return tree_map(lambda x: x.index_select(0, idx), params)


def evolve_with_elites(genomes, fitness, key, elites: int, mut_std: float, mutate_fn=None, *, prepare_children=None):
    """Return the next population and the old population indices of its elites.

    `fitness` holds one score per genome, shape `(pop,)`, higher is
    better. Ties keep the earlier population index first, so the
    result is deterministic for a given key. The elites fill the first
    `elites` slots unchanged, in fitness order. Parents for the mutated
    children in the other slots are drawn uniformly from the elites.
    `prepare_children(key, elites, parents, parent_indices)` can resize
    both batches before mutation. Parent indices refer to the original
    population, before sorting by fitness.
    """
    mutate = _mutate if mutate_fn is None else mutate_fn
    pop = int(tree_leaves(genomes)[0].shape[0])
    if not 0 < elites <= pop:
        raise ValueError(f"elites must be from 1 to the population size {pop}, not {elites}")
    fitness = torch.as_tensor(fitness, device=key.device)
    if fitness.shape != (pop,):
        raise ValueError(f"fitness shape {fitness.shape} is not ({pop},)")
    order = torch.argsort(-fitness, stable=True)
    elite_idx = order[:elites]
    elite_pop = _take(genomes, elite_idx)
    n_kids = pop - elites
    if n_kids == 0:
        return elite_pop, elite_idx
    pick_key, mut_key = rng.split(key, 2)
    parents = rng.randint(pick_key, (n_kids,), 0, elites)
    parent_pop = _take(elite_pop, parents)
    if prepare_children is not None:
        elite_pop, parent_pop = prepare_children(rng.fold_in(key, 2), elite_pop, parent_pop, elite_idx[parents])
    kids = torch.vmap(mutate, in_dims=(0, 0, None))(rng.split(mut_key, n_kids), parent_pop, mut_std)
    return tree_map(lambda a, b: torch.cat((a, b)), elite_pop, kids), elite_idx


def evolve_population(genomes, fitness, key, elites: int, mut_std: float, mutate_fn=None):
    """Keep the top `elites` genomes unchanged and mutate children for the rest (see `evolve_with_elites`)."""
    return evolve_with_elites(genomes, fitness, key, elites, mut_std, mutate_fn=mutate_fn)[0]
