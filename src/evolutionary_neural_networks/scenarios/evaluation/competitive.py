"""Validate a full Stage 1 population together in shared worlds to measure competition (#275)."""

from __future__ import annotations

from dataclasses import replace

import torch

from evolutionary_neural_networks.brains.registry import learning_off
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, restore_order, slot_order
from evolutionary_neural_networks.scenarios.evolution.selection import foraging_rank_inputs, rank_scores
from evolutionary_neural_networks.scenarios.stage_common import grouped
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, updated

EVAL_MODES = ("clone", "shared")
DEFAULT_EVAL_MODE = "clone"
PARALLEL_ACTIONS_THRESHOLD = 16

__all__ = [
    "DEFAULT_EVAL_MODE",
    "EVAL_MODES",
    "PARALLEL_ACTIONS_THRESHOLD",
    "evaluate_shared_population",
    "find_candidate_index",
    "shared_world_config",
]


def shared_world_config(base_cfg: WorldConfig, pop: int, eval_grid: tuple[int, int, int] | None = None) -> WorldConfig:
    """Return a shared-world `WorldConfig` holding all `pop` genomes with ADR 0025 parallel rounds when large."""
    pop = int(pop)
    grid = base_cfg.grid if eval_grid is None else Config(int(eval_grid[0]), int(eval_grid[1]), int(eval_grid[2]))
    body = replace(base_cfg.body, parallel_actions=pop >= PARALLEL_ACTIONS_THRESHOLD)
    return replace(base_cfg, grid=grid, max_agents=pop, body=body)


def find_candidate_index(genomes, best_single) -> int:
    """Return the first population index whose leaves match `best_single`."""

    def matches(leaf, target):
        if leaf.shape[1:] != target.shape:
            raise ValueError("best_single does not match population genome structure")
        return (leaf == target).reshape(len(leaf), -1).all(dim=1)

    flags = tree_leaves(tree_map(matches, genomes, best_single))
    if not flags:
        raise ValueError("best_single does not match population genome structure")
    candidates = torch.stack(flags).all(dim=0).nonzero()
    if len(candidates):
        return int(candidates[0, 0])
    raise ValueError("best_single was not found in the population genomes")


def _with_knockout_slot(genomes, candidate_idx: int):
    """Return a copy of `genomes` with only `candidate_idx` switched to `learning_off`."""
    candidate = tree_map(lambda x: x[candidate_idx], genomes)
    ko_single = learning_off(candidate)
    return tree_map(lambda pop_arr, single_arr: updated(pop_arr, candidate_idx, single_arr), genomes, ko_single)


def _run_shared_episode(evaluator, brain, genomes, seed_keys, *, run_seed: int, gen: int, pop: int):
    """Run all `pop` genomes together once per seed with shuffled slots, restored to population order."""
    order = population_order(run_seed, gen, pop)
    slots = [slot_order(run_seed, gen, int(seed), pop) for seed, _key in seed_keys]
    placed = tree_map(lambda x: x[order], genomes)
    food, alive = evaluator.episode(brain, grouped(placed, 1, pop), seed_keys, slot_orders=slots)
    seeds = len(seed_keys)
    return (
        restore_order(food.reshape(seeds, pop), order),
        restore_order(alive.reshape(seeds, pop), order),
    )


def evaluate_shared_population(
    evaluator,
    brain,
    genomes,
    seed_keys,
    *,
    run_seed: int,
    gen: int,
    survival_weight: float,
    steps: int,
    candidate_idx: int,
    survival_only: bool = False,
    run_knockout: bool = False,
    prefix: str = "eval",
) -> dict:
    """Score the full population in one shared world per seed and report candidate and competition metrics."""
    pop = int(tree_leaves(genomes)[0].shape[0])
    food, alive = _run_shared_episode(evaluator, brain, genomes, seed_keys, run_seed=run_seed, gen=gen, pop=pop)
    food_per = food.mean(axis=0)
    alive_per = alive.mean(axis=0)
    ranks = rank_scores(alive if survival_only else foraging_rank_inputs(food, alive, survival_weight))
    denom = float(steps) if steps > 0 else 1.0
    metrics = {
        f"{prefix}_food_plastic": float(food_per[candidate_idx]),
        f"{prefix}_alive_frac": float(alive_per[candidate_idx] / denom),
        f"{prefix}_competitive_rank": float(ranks[candidate_idx]),
        f"{prefix}_pop_food_mean": float(food_per.mean()),
        f"{prefix}_pop_food_best": float(food_per.max()),
        f"{prefix}_pop_alive_frac": float((alive_per / denom).mean()),
    }
    if run_knockout:
        ko_genomes = _with_knockout_slot(genomes, candidate_idx)
        ko_food, _ko_alive = _run_shared_episode(
            evaluator, brain, ko_genomes, seed_keys, run_seed=run_seed, gen=gen, pop=pop
        )
        metrics[f"{prefix}_food_knockout"] = float(ko_food.mean(axis=0)[candidate_idx])
    return metrics
