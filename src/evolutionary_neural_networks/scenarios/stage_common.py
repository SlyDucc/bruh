"""Shared helpers for the ADR 0013 evolution stages.

Small pieces the stage scripts and tests reuse: fresh and
warm-started populations, genome grouping for grouped worlds, and
network capacity metrics. Nothing here imports `experiments/`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, network_size
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainObs
from evolutionary_neural_networks.matter.world import WorldConfig, init_world

__all__ = [
    "build_batched_states",
    "capacity_metrics",
    "grouped",
    "init_population_from_genome",
    "random_population",
    "single_grouped",
]


def random_population(brain, count: int, seed: int):
    """Return `count` fresh random genomes for `brain` from `seed`."""
    obs = BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.zeros((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), jnp.bool_),
    )
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    make = jax.jit(lambda ks: jax.vmap(lambda k: brain.init(k, brain.initialize_carry(k, None), obs))(ks))
    return make(keys)


def init_population_from_genome(genome: dict, pop: int, key: jax.Array, mutate_fn, mut_std: float) -> dict:
    """Build a population whose slot 0 is `genome` exactly, the rest mutated."""
    pop = int(pop)
    if pop < 1:
        raise ValueError(f"pop must be 1 or more, not {pop}")
    if pop == 1:
        return tile_genome(genome, 1)
    kids = jax.vmap(lambda k: mutate_fn(k, genome, float(mut_std)))(jax.random.split(key, pop - 1))
    return jax.tree.map(lambda g, k: jnp.concatenate([jnp.asarray(g)[None, ...], k], axis=0), genome, kids)


def grouped(genomes, groups: int, agents: int):
    """Reshape a flat population to `(groups, agents)` genome groups."""
    return jax.tree.map(lambda x: x.reshape((groups, agents) + x.shape[1:]), genomes)


def single_grouped(single_genome, agents: int, groups: int):
    """Tile one genome to `groups` worlds of `agents` clones, grouped."""
    tiled = tile_genome(single_genome, groups * agents)
    return jax.tree.map(lambda x: x.reshape((groups, agents) + x.shape[1:]), tiled)


def capacity_metrics(genomes, h_max: int, n_out: int = N_ACTIONS) -> dict:
    """Return hidden-neuron and synapse means, maxima, and near-cap fraction."""
    conns, hidden = network_size(genomes, n_out=n_out)
    hidden_arr = np.asarray(hidden, dtype=np.float64)
    conns_arr = np.asarray(conns, dtype=np.float64)
    return {
        "hidden_mean": float(hidden_arr.mean()),
        "hidden_max": float(hidden_arr.max()),
        "hidden_near_cap_frac": float((hidden_arr >= 0.9 * int(h_max)).mean()),
        "synapses_mean": float(conns_arr.mean()),
        "synapses_max": float(conns_arr.max()),
    }


_BATCH_BUILDERS: dict[tuple[object, WorldConfig, int, int], object] = {}


def build_batched_states(cfg, chem, brain, cells_batch, spawn_batch, keys, groups: int):
    """Build `(seeds * groups)` world states under one jit compile.

    `cells_batch` is a stacked `Cells` pytree with a leading seeds axis,
    `spawn_batch` has shape `(seeds, agents, 3)`, and `keys` has shape
    `(seeds, 2)`. Spawn positions stay traced arrays, so no static-arg
    recompilation happens per seed. The per-seed key splits and carry
    replacement match the legacy per-seed stage builders exactly, so
    batched states are bit-identical to sequential per-seed builds.
    """
    groups = int(groups)
    brain_key = (type(brain), brain.config) if type(brain) is GrowingBrain else id(brain)
    cache_key = (brain_key, cfg, id(chem), groups)
    build = _BATCH_BUILDERS.get(cache_key)
    if build is None:
        agents = int(cfg.max_agents)

        def one_seed(cells_s, spawn_s, key_s):
            base = init_world(cfg, chem, brain, key_s, spawn_pos=spawn_s, cells=cells_s)
            if groups == 1:
                return jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), base)
            key_a, key_b = jax.random.split(key_s)
            carry_keys = jax.random.split(key_a, groups * agents).reshape(groups, agents, 2)
            carries = jax.vmap(lambda kk: jax.vmap(lambda k: brain.initialize_carry(k, None))(kk))(carry_keys)
            states = jax.tree.map(lambda x: jnp.broadcast_to(x, (groups,) + x.shape), base)
            return states.replace(brain_carry=carries, key=jax.random.split(key_b, groups))

        @jax.jit
        def build(cells_b, spawn_b, keys_b):
            stacked = jax.vmap(one_seed)(cells_b, spawn_b, keys_b)
            seeds = int(cells_b.material.shape[0])
            return jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), stacked)

        _BATCH_BUILDERS[cache_key] = build
    return build(cells_batch, spawn_batch, keys)
