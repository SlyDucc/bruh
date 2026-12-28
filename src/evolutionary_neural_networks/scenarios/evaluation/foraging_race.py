"""Helpers for Stage 1 fitness terms, fresh-world paired finalist racing, and mutation overrides."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from evolutionary_neural_networks.brains.registry import network_size
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, restore_order, slot_order
from evolutionary_neural_networks.scenarios.evolution.selection import top_genomes
from evolutionary_neural_networks.scenarios.stage_common import grouped
from evolutionary_neural_networks.tensors import as_numpy, tree_map

__all__ = [
    "FINALIST_PLACEMENT_OFFSET",
    "apply_mutation_overrides",
    "placed_subset",
    "run_stage1_paired",
    "run_stage1_race",
    "stage1_score_matrix",
    "survival_stats",
]

FINALIST_PLACEMENT_OFFSET = 101
_MUTATION_FIELDS = ("mut_add_conn", "mut_del_conn", "mut_add_neuron", "mut_del_neuron")


def apply_mutation_overrides(brain_cfg, args):
    """Apply any explicitly set structural mutation rates from `args` onto `brain_cfg`.

    Only the growing brain changes its size, so other brains refuse these rates and `neuron_cost`.
    """
    updates = {name: getattr(args, name, None) for name in _MUTATION_FIELDS}
    updates = {name: value for name, value in updates.items() if value is not None}
    if brain_cfg.architecture != "growing" and (updates or args.neuron_cost):
        raise ValueError(f"the {brain_cfg.architecture} brain has a fixed size: it takes no --mut-* or --neuron-cost")
    return replace(brain_cfg, **updates) if updates else brain_cfg


def stage1_score_matrix(food: np.ndarray, alive: np.ndarray, hidden: np.ndarray | None, args) -> np.ndarray:
    """Return per-seed fitness scores `(seeds, pop)` using food weight, survival weight, and neuron cost.

    When `food_weight == 0.0`, survival is divided by `args.steps` so `neuron_cost` scales as a fraction
    of the episode lifetime. When defaults are used (`food_weight=1.0, neuron_cost=0.0`), the formula
    matches `food + survival_weight * alive` exactly.
    """
    food_arr = np.asarray(food, dtype=np.float64)
    alive_arr = np.asarray(alive, dtype=np.float64)
    seeds, pop = food_arr.shape[0], int(args.pop)
    food_m = food_arr.reshape(seeds, pop)
    alive_m = alive_arr.reshape(seeds, pop)
    food_w = float(getattr(args, "food_weight", 1.0))
    surv_w = float(args.survival_weight)
    neuron_cost = float(getattr(args, "neuron_cost", 0.0))
    alive_term = alive_m / float(args.steps) if food_w == 0.0 else alive_m
    scores = food_w * food_m + surv_w * alive_term
    if neuron_cost > 0.0:
        if hidden is None:
            raise ValueError("neuron cost requires hidden neuron counts")
        scores = scores - neuron_cost * as_numpy(hidden, dtype=np.float64).reshape(1, pop)
    return scores


def placed_subset(ctx, gen: int, genomes, indices: np.ndarray, pairs):
    """Evaluate a genome subset with shuffled group placement and spawn slot order."""
    args = ctx.args
    n = len(indices)
    placement_seed = args.seed + FINALIST_PLACEMENT_OFFSET
    order = population_order(placement_seed, gen, n)
    slots = [slot_order(placement_seed, gen, seed, args.agents_per_world) for seed, _key in pairs]
    assigned = indices[order]
    placed = tree_map(lambda x: x[assigned], genomes)
    food, alive = ctx.evaluator.episode(
        ctx.brain, grouped(placed, n // args.agents_per_world, args.agents_per_world), pairs, slot_orders=slots
    )
    shape = food.shape
    return tuple(restore_order(x.reshape(shape[0], -1), order).reshape(shape) for x in (food, alive))


def survival_stats(alive: np.ndarray, steps: int, prefix: str) -> dict:
    """Return survival mean, fraction, spread, median, and p90 across evaluation seeds."""
    per_seed = np.asarray(alive, dtype=np.float64).mean(axis=(1, 2))
    return {
        f"{prefix}_alive_frac": float(per_seed.mean() / steps),
        f"{prefix}_alive_steps": float(per_seed.mean()),
        f"{prefix}_alive_std": float(per_seed.std()),
        f"{prefix}_alive_p50": float(np.median(per_seed)),
        f"{prefix}_alive_p90": float(np.percentile(per_seed, 90)),
    }


def run_stage1_paired(ctx, genomes, food, alive):
    """Update the cumulative paired-SE gate directly from a single full-population rollout."""
    args = ctx.args
    _conns, hidden = network_size(genomes, n_out=ctx.brain_cfg.n_outputs)
    hidden_arr = as_numpy(hidden, dtype=np.float64).reshape(-1)
    scores = stage1_score_matrix(food, alive, hidden_arr, args)
    scores -= layer_cost(args, genomes)
    food_m = np.asarray(food, dtype=np.float64).reshape(scores.shape)
    surv_m = np.asarray(alive, dtype=np.float64).reshape(scores.shape) / float(args.steps)
    fitness, race_metrics = ctx.paired_race.observe(scores, np.arange(args.pop, dtype=np.int64), args.pop)
    means = scores.mean(axis=0)
    metrics = {
        "fitness_mean": float(scores.mean()),
        "fitness_best": float(means.max()),
        "alive_champ": float(surv_m[:, 0].mean()),
        "alive_elites": float(surv_m[:, 1 : args.elites].mean()) if args.elites > 1 else float(surv_m[:, 0].mean()),
        "alive_children": float(surv_m[:, args.elites :].mean()),
        "food_champ": float(food_m[:, 0].mean()),
        "food_children": float(food_m[:, args.elites :].mean()),
        "neuron_cost_mean": float(getattr(args, "neuron_cost", 0.0) * hidden_arr.mean()),
        **race_metrics,
    }
    if hasattr(ctx, "capacity"):
        metrics["parent_fitness"] = means
    return fitness, metrics


def run_stage1_race(ctx, gen: int, genomes, fin_pairs, screen_food, screen_alive):
    """Run Stage B fresh-world finalist evaluation and update the cumulative paired-SE gate."""
    args = ctx.args
    _conns, hidden = network_size(genomes, n_out=ctx.brain_cfg.n_outputs)
    hidden_arr = as_numpy(hidden, dtype=np.float64).reshape(-1)
    screen_scores = stage1_score_matrix(screen_food, screen_alive, hidden_arr, args)
    cost = layer_cost(args, genomes)
    screen_scores -= cost
    screen_mean = screen_scores.mean(axis=0)
    n_challengers = args.finalists - args.elites
    elite_idx = np.arange(args.elites, dtype=np.int64)
    child_idx = top_genomes(screen_mean[args.elites :], n_challengers) + args.elites
    finalists = np.concatenate([elite_idx, child_idx])
    food_f, alive_f = placed_subset(ctx, gen, genomes, finalists, fin_pairs)
    food_fa = np.asarray(food_f, dtype=np.float64).reshape(len(fin_pairs), len(finalists))
    alive_fa = np.asarray(alive_f, dtype=np.float64).reshape(len(fin_pairs), len(finalists))
    fin_args = replace(args, pop=len(finalists))
    score_f = stage1_score_matrix(food_fa, alive_fa, hidden_arr[finalists], fin_args)
    score_f -= cost[finalists]
    fitness, race_metrics = ctx.paired_race.observe(score_f, finalists, args.pop)
    surv_f = alive_fa / float(args.steps)
    means = score_f.mean(axis=0)
    metrics = {
        "fitness_mean": float(score_f.mean()),
        "fitness_best": float(means.max()),
        "alive_champ": float(surv_f[:, 0].mean()),
        "alive_elites": float(surv_f[:, 1 : args.elites].mean()) if args.elites > 1 else float(surv_f[:, 0].mean()),
        "alive_children": float(surv_f[:, args.elites :].mean()),
        "food_champ": float(food_fa[:, 0].mean()),
        "food_children": float(food_fa[:, args.elites :].mean()),
        "neuron_cost_mean": float(getattr(args, "neuron_cost", 0.0) * hidden_arr.mean()),
        **race_metrics,
    }
    if hasattr(ctx, "capacity"):
        parent_fitness = np.full(args.pop, -np.inf)
        parent_fitness[finalists] = means
        metrics["parent_fitness"] = parent_fitness
    return fitness, metrics
