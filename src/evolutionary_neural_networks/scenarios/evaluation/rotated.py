"""Schedule four world orientations and score grouped training episodes for Stages 3 and 4."""

import numpy as np

from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.stage_common import eval_keys, grouped, train_keys, train_world_seeds

TRAIN_SEED_MOD = 10_000


def _schedule(seeds, keys):
    return [(seed, i % 4, key) for i, (seed, key) in enumerate(zip(seeds, keys, strict=True))]


def evaluation_schedule(args, base: int):
    return _schedule(range(base, base + args.eval_seeds), eval_keys(args.seed, args.eval_seeds))


def train_rotated(ctx, gen: int, genomes):
    """Return charged fitness, shared history metrics and the task's mean flags."""
    args = ctx.args
    keys = train_keys(args.seed, gen, args.seeds)
    seeds = train_world_seeds(args.seed, gen, args.seeds, TRAIN_SEED_MOD)
    schedules = _schedule(seeds, keys)
    food, alive, flags = ctx.evaluator.episode_grouped(ctx.brain, grouped(genomes, ctx.groups, ctx.agents), schedules)
    food_per = food.mean(axis=0, dtype=np.float64).reshape(-1)
    alive_per = alive.mean(axis=0, dtype=np.float64).reshape(-1)
    fitness = food_per + args.survival_weight * alive_per
    fitness = (fitness - layer_cost(args, genomes)).astype(np.float32)
    flag_means = flags.mean(axis=(0, 1))
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "fitness_mean": float(fitness.mean()),
        "alive_frac": float((alive_per / args.steps).mean()),
    }
    return fitness, row, flag_means
