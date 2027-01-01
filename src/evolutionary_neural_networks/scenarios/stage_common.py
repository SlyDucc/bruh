"""Shared helpers for the ADR 0013 evolution stages.

Small pieces the stage scripts and tests reuse: fresh and
warm-started populations, genome grouping for grouped worlds, and
network capacity metrics. Nothing here imports `experiments/`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig, BrainObs
from evolutionary_neural_networks.brains.registry import network_size
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import as_numpy, tree_leaves, tree_map, updated

__all__ = [
    "PLANT_ENERGY",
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
    "with_plant_energy",
    "world_config",
    "world_sequence",
]

# Eating a plant removes a source of future seeds and fruit.
PLANT_ENERGY = -1.0

# Offsets from the run seed that keep the train and eval key streams apart.
# Saved runs depend on these values: the viewer replays a train world from them.
_TRAIN_KEY_STRIDE = 10_007
_EVAL_KEY_OFFSET = 999_983


def random_population(brain, count: int, seed: int):
    """Return one fresh genome per key using the supplied brain's settings."""
    config = getattr(brain, "config", None)
    obs = BrainObs.zeros(config if isinstance(config, BrainConfig) else BrainConfig())
    keys = rng.split(rng.key(seed), count)
    return torch.vmap(lambda k: brain.init(k, brain.initialize_carry(k, None), obs))(keys)


def init_population_from_genome(genome: dict, pop: int, key: torch.Tensor, mutate_fn, mut_std: float) -> dict:
    """Build a population whose slot 0 is `genome` exactly, the rest mutated."""
    pop = int(pop)
    if pop < 1:
        raise ValueError(f"pop must be 1 or more, not {pop}")
    if pop == 1:
        return tile_genome(genome, 1)
    parents = tile_genome(genome, pop - 1)
    kids = torch.vmap(lambda k, g: mutate_fn(k, g, float(mut_std)))(rng.split(key, pop - 1), parents)
    return tree_map(lambda g, k: torch.cat((g.unsqueeze(0), k)), genome, kids)


def grouped(genomes, groups: int, agents: int):
    """Reshape a flat population to `(groups, agents)` genome groups."""
    return tree_map(lambda x: x.reshape((groups, agents) + x.shape[1:]), genomes)


def single_grouped(single_genome, agents: int, groups: int):
    """Tile one genome to `groups` worlds of `agents` clones, grouped."""
    return grouped(tile_genome(single_genome, groups * agents), groups, agents)


def repeat_seeds(tree, seeds: int):
    """Repeat each leaf for `seeds` seeds and flatten the two leading axes in seed-major order."""
    return tree_map(lambda x: torch.cat([x] * seeds), tree)


def run_chunked(rollout, inputs: tuple, max_worlds: int) -> tuple[np.ndarray, ...]:
    """Call `rollout(*inputs)` on at most `max_worlds` worlds at a time and join each output as float32."""
    total = int(tree_leaves(inputs)[0].shape[0])
    parts = []
    for start in range(0, total, max_worlds):
        chunk = tree_map(lambda x, start=start: x[start : start + max_worlds], inputs)
        parts.append([as_numpy(out, dtype=np.float32) for out in rollout(*chunk)])
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def run_paired(rollout, states, genomes_a, genomes_b, extras: Iterable = ()) -> tuple[tuple, tuple]:
    """Run two genome sets on identical worlds and split their outputs along the batch axis."""
    both_states, both_extras = tree_map(lambda x: torch.cat((x, x)), (states, tuple(extras)))
    genomes = tree_map(lambda a, b: torch.cat((a, b)), genomes_a, genomes_b)
    out = rollout(both_states, genomes, *both_extras)
    half = int(tree_leaves(states)[0].shape[0])
    return tuple(x[:half] for x in out), tuple(x[half:] for x in out)


def with_plant_energy(chem, value):
    """Keep catalog values for older runs, which did not record a plant energy override."""
    if value is None:
        return chem
    return chem.replace(energy=updated(chem.energy, chem.names.index("plant"), value))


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


def train_keys(seed: int, gen: int, seeds: int) -> list[torch.Tensor]:
    """Return one PRNG key per train world of generation `gen`."""
    return list(rng.split(rng.key(seed + _TRAIN_KEY_STRIDE * gen), seeds))


def train_worlds(seed: int, gen: int, seeds: int, finalist_seeds: int, mod: int) -> list[tuple[int, torch.Tensor]]:
    """Return the `(world seed, key)` pairs of a generation: `seeds` for the population, then the finalist worlds.

    The world seed decides the landscape type, by its remainder. Without the rotation, 2 + 8 worlds would give the
    population the same two of five types in every generation.
    """
    total = seeds + finalist_seeds
    worlds = list(zip(train_world_seeds(seed, gen, total, mod), train_keys(seed, gen, total), strict=True))
    shift = gen * seeds % total
    return worlds[shift:] + worlds[:shift]


def eval_keys(seed: int, count: int) -> list[torch.Tensor]:
    """Return one PRNG key per eval world, from a stream apart from every train generation."""
    return list(rng.split(rng.key(seed + _EVAL_KEY_OFFSET), count))


def world_sequence(base: int, count: int, *, offset: int = 0) -> list[tuple[int, torch.Tensor]]:
    """Read a slice of consecutive world seeds and their original physics keys."""
    start = base + offset
    if offset < 0 or start + count > 2**32:
        raise ValueError("Expected a nonnegative offset within the unsigned 32-bit world seed range")
    key = rng.key(base)
    if offset:
        # Index the original split without allocating all the preceding keys (test_compare.py).
        indices = torch.arange(offset, offset + count, device=key.device)
        keys = rng.fold_in(key.expand(count, -1), indices)
    else:
        keys = rng.split(key, count)
    return list(zip(range(start, start + count), keys, strict=True))


def causal_ratio(numerator: float, denominator: float) -> float:
    """Return the causal ratio of an arm over its control, infinite when only the numerator is positive."""
    return numerator / denominator if denominator > 0 else (float("inf") if numerator > 0 else 0.0)


def capacity_metrics(genomes, h_max: int, n_out: int = N_ACTIONS, *, selected: int | None = None) -> dict:
    """Return population statistics and optionally the selected genome's active counts."""
    return capacity_from_counts(genomes, h_max, *network_size(genomes, n_out=n_out), selected=selected)


def capacity_from_counts(genomes, h_max: int, conns, hidden, *, selected: int | None = None) -> dict:
    """Build the generation row from the active counts for the chosen wiring layout."""
    hidden_arr = as_numpy(hidden, dtype=np.float64)
    conns_arr = as_numpy(conns, dtype=np.float64)
    metrics = {
        "hidden_mean": float(hidden_arr.mean()),
        "hidden_max": float(hidden_arr.max()),
        "hidden_near_cap_frac": float((hidden_arr >= 0.9 * int(h_max)).mean()),
        "synapses_mean": float(conns_arr.mean()),
        "synapses_max": float(conns_arr.max()),
    }
    if selected is not None:
        metrics["hidden_selected"] = int(hidden_arr[selected])
        metrics["synapses_selected"] = int(conns_arr[selected])
    if isinstance(genomes, dict) and "ret_mask" in genomes:
        ret_arr = as_numpy(genomes["ret_mask"].sum(axis=-1), dtype=np.float64)
        metrics["retina_mean"] = float(ret_arr.mean())
        metrics["retina_max"] = float(ret_arr.max())
    return metrics


def build_batched_states(cfg, chem, brain, cells_batch, spawn_batch, keys, groups: int):
    """Build one world per seed, then give each group its own carry and world key in seed-major order."""
    base = init_world(cfg, chem, brain, keys, spawn_pos=spawn_batch, cells=cells_batch)
    if groups == 1:
        return base

    # The viewer reconstructs group zero from these two streams (tests/python/viewer/test_replay_matches_training.py).
    carry_keys, world_keys = rng.split(keys).unbind(-2)
    agent_keys = rng.split(carry_keys, groups * cfg.max_agents).reshape(-1, 2)
    carries = torch.vmap(lambda k: brain.initialize_carry(k, None))(agent_keys)
    carries = tree_map(lambda x: x.unflatten(0, (len(keys) * groups, cfg.max_agents)), carries)
    states = tree_map(lambda x: x.repeat_interleave(groups, dim=0), base.replace(brain_carry={}))
    return states.replace(brain_carry=carries, key=rng.split(world_keys, groups).reshape(-1, 2))
