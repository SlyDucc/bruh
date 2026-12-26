"""Shared helpers for the ADR 0013 evolution stages.

Small pieces the stage scripts and tests reuse: fresh and
warm-started populations, genome grouping for grouped worlds, and
network capacity metrics. Nothing here imports `experiments/`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig, BrainObs
from evolutionary_neural_networks.brains.registry import make_brain, network_size
from evolutionary_neural_networks.brains.sequence import SequenceBrain
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from sim.cells import Config
from sim.chemistry import Chemistry

__all__ = [
    "build_batched_states",
    "capacity_metrics",
    "causal_ratio",
    "eval_keys",
    "grouped",
    "init_population_from_genome",
    "random_population",
    "repeat_seeds",
    "run_chunked",
    "run_paired",
    "sensing_body",
    "single_grouped",
    "train_keys",
    "train_world_seeds",
    "train_worlds",
    "world_config",
]

# Offsets from the run seed that keep the train and eval key streams apart.
# Saved runs depend on these values: the viewer replays a train world from them.
_TRAIN_KEY_STRIDE = 10_007
_EVAL_KEY_OFFSET = 999_983


def _init_genomes(brain, keys: jax.Array):
    """Return one fresh genome per key."""
    config = getattr(brain, "config", None)
    obs = BrainObs.zeros(config if isinstance(config, BrainConfig) else BrainConfig())
    return jax.vmap(lambda k: brain.init(k, brain.initialize_carry(k, None), obs))(keys)


_compiled_init_genomes = jax.jit(_init_genomes, static_argnums=0)


def _initializer_layout(brain) -> tuple[BrainConfig, int] | None:
    """Share built-in initializers only when the constructor reproduces their settings."""
    if type(brain) is GrowingBrain and brain.config.architecture == "growing":
        # Neither initializer uses the input-group array. Avoid building or reading a device array to compare it.
        config = replace(brain.config, input_rules=False) if brain.config.input_rules else brain.config
        slots = 0 if brain.slots == config.synapse_slots else brain.slots
        default = GrowingBrain(config, float_slots=slots)
        if vars(brain) == {**vars(default), "config": brain.config, "input_group": brain.input_group}:
            return brain.config, slots
    elif type(brain) is SequenceBrain:
        default = SequenceBrain(brain.config)
        if type(default.core) is not type(brain.core) or vars(default.core) != vars(brain.core):
            return None
        if vars(brain) == {**vars(default), "core": brain.core}:
            return brain.config, 0
    return None


@jax.jit(static_argnums=(0, 1))
def _configured_genomes(config: BrainConfig, slots: int, keys: jax.Array):
    """Trace one initializer per built-in brain layout, even when the next run creates a new brain."""
    return _init_genomes(make_brain(config, float_slots=slots), keys)


def random_population(brain, count: int, seed: int):
    """Return `count` fresh random genomes for `brain` from `seed`."""
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    layout = _initializer_layout(brain)
    if layout is not None:
        return _configured_genomes(*layout, keys)
    try:
        hash(brain)
    except TypeError:
        # Injected viewer brains can be unhashable, so JAX cannot use them as static arguments.
        return _init_genomes(brain, keys)
    return _compiled_init_genomes(brain, keys)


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


def repeat_seeds(tree, seeds: int):
    """Repeat each leaf for `seeds` seeds and flatten the two leading axes in seed-major order."""
    return jax.tree.map(lambda x: jnp.concatenate([jnp.asarray(x)] * seeds, axis=0), tree)


def run_chunked(rollout, inputs: tuple, max_worlds: int) -> tuple[np.ndarray, ...]:
    """Call `rollout(*inputs)` on at most `max_worlds` worlds at a time; return each output joined as float32."""
    total = int(jax.tree.leaves(inputs)[0].shape[0])
    parts = []
    for start in range(0, total, max_worlds):
        chunk = jax.tree.map(lambda x, start=start: x[start : start + max_worlds], inputs)
        parts.append([np.asarray(out, dtype=np.float32) for out in rollout(*chunk)])
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def run_paired(rollout, states, genomes_a, genomes_b, extras: Iterable = ()) -> tuple[tuple, tuple]:
    """Run two genome sets on the same worlds in one launch; return the outputs of each set."""
    both_states, both_extras = jax.tree.map(lambda x: jnp.concatenate([x, x], axis=0), (states, tuple(extras)))
    genomes = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), genomes_a, genomes_b)
    out = rollout(both_states, genomes, *both_extras)
    half = int(jax.tree.leaves(states)[0].shape[0])
    return tuple(x[:half] for x in out), tuple(x[half:] for x in out)


def sensing_body(options: Mapping) -> BodyConfig:
    """Return the body with the vision, eating, and energy options of a run; unset options keep defaults."""
    names = ("vision_rays", "vision_range", "eat_cost", "initial_energy")
    return BodyConfig(**{name: options[name] for name in names if options.get(name) is not None})


def world_config(args) -> WorldConfig:
    """Return the per-world config of a stage run from its grid, agents, physics ticks, and fluid flow options."""
    return WorldConfig(
        grid=Config(args.grid[0], args.grid[1], args.grid[2]),
        body=sensing_body(vars(args)),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
        fluid_flow=args.fluid_flow,
    )


def train_world_seeds(seed: int, gen: int, seeds: int, mod: int) -> list[int]:
    """Return the world seeds of generation `gen`: `seeds` consecutive values per generation, wrapped at `mod`."""
    return [(seed + gen * seeds + s) % mod for s in range(seeds)]


def train_keys(seed: int, gen: int, seeds: int) -> list[jax.Array]:
    """Return one PRNG key per train world of generation `gen`."""
    return list(jax.random.split(jax.random.PRNGKey(seed + _TRAIN_KEY_STRIDE * gen), seeds))


def train_worlds(seed: int, gen: int, seeds: int, finalist_seeds: int, mod: int) -> list[tuple[int, jax.Array]]:
    """Return the `(world seed, key)` pairs of a generation: `seeds` for the population, then the finalist worlds.

    The world seed decides the landscape type, by its remainder. Without the rotation, 2 + 8 worlds would give the
    population the same two of five types in every generation.
    """
    total = seeds + finalist_seeds
    worlds = list(zip(train_world_seeds(seed, gen, total, mod), train_keys(seed, gen, total), strict=True))
    shift = gen * seeds % total
    return worlds[shift:] + worlds[:shift]


def eval_keys(seed: int, count: int) -> list[jax.Array]:
    """Return one PRNG key per eval world, from a stream apart from every train generation."""
    return list(jax.random.split(jax.random.PRNGKey(seed + _EVAL_KEY_OFFSET), count))


def causal_ratio(numerator: float, denominator: float) -> float:
    """Return the causal ratio of an arm over its control, infinite when only the numerator is positive."""
    return numerator / denominator if denominator > 0 else (float("inf") if numerator > 0 else 0.0)


def capacity_metrics(genomes, h_max: int, n_out: int = N_ACTIONS) -> dict:
    """Return hidden-neuron and synapse means, maxima, and near-cap fraction."""
    return capacity_from_counts(genomes, h_max, *network_size(genomes, n_out=n_out))


def capacity_from_counts(genomes, h_max: int, conns, hidden) -> dict:
    """Build the generation row from the active counts for the chosen wiring layout."""
    hidden_arr = np.asarray(hidden, dtype=np.float64)
    conns_arr = np.asarray(conns, dtype=np.float64)
    metrics = {
        "hidden_mean": float(hidden_arr.mean()),
        "hidden_max": float(hidden_arr.max()),
        "hidden_near_cap_frac": float((hidden_arr >= 0.9 * int(h_max)).mean()),
        "synapses_mean": float(conns_arr.mean()),
        "synapses_max": float(conns_arr.max()),
    }
    if isinstance(genomes, dict) and "ret_mask" in genomes:
        ret_arr = np.asarray(genomes["ret_mask"].sum(axis=-1), dtype=np.float64)
        metrics["retina_mean"] = float(ret_arr.mean())
        metrics["retina_max"] = float(ret_arr.max())
    return metrics


_BATCH_BUILDERS: dict[tuple[object, WorldConfig, object, int], Callable] = {}


def build_batched_states(cfg, chem, brain, cells_batch, spawn_batch, keys, groups: int):
    """Build `(seeds * groups)` world states under one jit compile.

    `cells_batch` is a stacked `Cells` pytree with a leading seeds axis, `spawn_batch` has shape `(seeds, agents, 3)`,
    and `keys` has shape `(seeds, 2)`. Spawn positions stay traced arrays, so no recompilation happens per seed.
    Batched states are bit-identical to sequential per-seed builds.
    """
    groups = int(groups)
    layout = _initializer_layout(brain)
    brain_key = layout if layout is not None else id(brain)
    # Keep only the ordered material names in the compiled closure. Pass each run's numeric tables to JAX.
    names = chem.names if isinstance(chem, Chemistry) else None
    tables = chem.replace(names=()) if names is not None else None
    cache_key = (brain_key, cfg, names if names is not None else id(chem), groups)
    build = _BATCH_BUILDERS.get(cache_key)
    if build is None:
        agents = int(cfg.max_agents)
        injected = chem if names is None else None
        if layout is not None:
            brain = make_brain(layout[0], float_slots=layout[1])

        def one_seed(catalog, cells_s, spawn_s, key_s):
            base = init_world(cfg, catalog, brain, key_s, spawn_pos=spawn_s, cells=cells_s)
            if groups == 1:
                return jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), base)
            key_a, key_b = jax.random.split(key_s)
            carry_keys = jax.random.split(key_a, groups * agents).reshape(groups, agents, 2)
            carries = jax.vmap(lambda kk: jax.vmap(lambda k: brain.initialize_carry(k, None))(kk))(carry_keys)
            states = jax.tree.map(lambda x: jnp.broadcast_to(x, (groups,) + x.shape), base)
            return states.replace(brain_carry=carries, key=jax.random.split(key_b, groups))

        @jax.jit
        def build(cells_b, spawn_b, keys_b, values):
            catalog = injected if values is None else values.replace(names=names)
            stacked = jax.vmap(partial(one_seed, catalog))(cells_b, spawn_b, keys_b)
            seeds = int(cells_b.material.shape[0])
            return jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), stacked)

        _BATCH_BUILDERS[cache_key] = build
    return build(cells_batch, spawn_batch, keys, tables)
