"""Select Stage 2 agents under changing food values or the earlier paired color task."""

import time
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.brains.sequence import memory_off
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator, holdout_pairs
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.mutation_probe import record_probe
from evolutionary_neural_networks.scenarios.evolution.placement import population_order
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.evolution.selection import finalist_fitness, top_genomes
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    checkpoint_brain,
    stage_context,
)
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    eval_keys,
    grouped,
    repeat_seeds,
    run_chunked,
    single_grouped,
    train_worlds,
    with_plant_energy,
    world_config,
)
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.tasks.lifetime import make_rollout, schedule
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, tree_stack

# Both reward rules of a default generation (64 genomes, 4 agents per world, 4 seeds) fit in one launch.
# Fewer launches repeat less fixed cost per step. Lower this if a large brain does not fit in device memory.
MAX_WORLDS = 128


def forage_world(grid, smoke: bool) -> tuple[tuple[int, int, int], str]:
    """Return the grid and environment mix of the foraging part. The stage grid is only the color choice arena."""
    if smoke:
        return tuple(grid), "ecosystem"
    return (32, 16, 32), "arid,ecosystem,forest,highlands,wetland"


def setup(args):
    if args.resume_population:
        previous = args.population.state["arguments"]
        if "curriculum" not in previous or previous["curriculum"] != args.curriculum:
            raise ValueError("Use --init-population to discard the original Stage 2 fitness scores.")
    chem = with_plant_energy(compile_catalog(), args.plant_energy)
    init, config = stage_start(args, matter_brain_config())
    brain = make_brain(config)
    cfg = world_config(args)

    def bind_brain(ctx):
        if args.curriculum == "ecosystem":
            worlds = EnvironmentMix.from_options("ecosystem", extra_food_density=args.extra_food_density)
            ctx.forage = ForagingEvaluator(chem, cfg, args.steps, worlds)
            ctx.run = partial(
                adaptation.rollout,
                chem=chem,
                brain=ctx.brain,
                config=cfg,
                steps=args.steps,
                interval=args.food_interval,
            )
            return
        forage_grid, environment = forage_world(args.grid, args.smoke)
        forage_cfg = world_config(replace(args, grid=forage_grid))
        worlds = EnvironmentMix.from_options(environment)
        ctx.run = make_rollout(chem, ctx.brain, cfg, args.steps, meal_rest=args.meal_rest)
        ctx.forage = ForagingEvaluator(chem, forage_cfg, args.forage_steps, worlds)

    return stage_context(
        args,
        brain,
        config,
        init,
        probe=record_probe(chem, cfg.body) if args.mutation_effect else None,
        chem=chem,
        cfg=cfg,
        bind_brain=bind_brain,
    )


def _pack(brain, genomes):
    return torch.vmap(torch.vmap(brain.prepare))(genomes)


def paired_choices(ctx, genomes, seeds, keys):
    """Run both hidden rules together because batch width can change the first meal."""
    args = ctx.args
    groups = tree_leaves(genomes)[0].shape[0]
    worlds = [build_stage2_cells(ctx.cfg.grid, ctx.chem, s, args.agents_per_world) for s in seeds]
    cells, spawn = zip(*worlds, strict=True)
    batch = tree_stack(cells)
    states = build_batched_states(
        ctx.cfg, ctx.chem, ctx.brain, batch, torch.as_tensor(np.stack(spawn)), torch.stack(tuple(keys)), groups
    )
    starts, rules, colors = zip(*(schedule(s, args.color_periods, args.steps) for s in seeds), strict=True)

    def duplicate(x):
        return torch.cat([x, x])

    def expand(xs):
        return torch.as_tensor(np.stack(xs)).repeat_interleave(groups, dim=0)

    def run_pairs(states, genomes, starts, rules, colors):
        states, genomes, starts, colors = tree_map(duplicate, (states, genomes, starts, colors))
        choices, alive = ctx.run(states, genomes, starts, torch.cat([rules, ~rules]), colors)
        if not alive.all():
            raise RuntimeError("Lifetime assay lost an agent")
        return choices.chunk(2)

    inputs = (states, repeat_seeds(genomes, len(seeds)), expand(starts), expand(rules), expand(colors))
    original, inverted = run_chunked(run_pairs, inputs, MAX_WORLDS // 2)
    choices = np.stack([original, inverted])
    return choices.reshape(2, len(seeds), groups, args.steps, args.agents_per_world), np.stack(starts)


def score_choices(choices, starts):
    """Compare follow-up meals after the first taste of each new color pair."""
    scores = []
    coverage = []
    for worlds, boundaries in zip(choices.transpose(1, 0, 2, 3, 4), starts, strict=True):
        for section in np.split(worlds, boundaries[1:], axis=2):
            later = np.where(np.cumsum(section != 0, axis=2) > 1, section, 0)
            counts = (later != 0).sum(axis=2)
            matched = (counts > 0).all(axis=0)
            signed = later.sum(axis=2) / np.maximum(counts, 1)
            scores.append(np.where(matched, signed.mean(axis=0), 0))
            coverage.append(matched)
    return np.mean(scores, axis=0).reshape(-1), float(np.mean(coverage))


def ecosystem_scores(ctx, genomes, seeds, keys):
    """Compare reserves over the same scheduled time, even when one agent dies earlier."""
    args = ctx.args
    groups = tree_leaves(genomes)[0].shape[0]
    pairs = list(zip(seeds, keys, strict=True))
    batches = []
    for states, part, capacity in ctx.forage.world_batches(ctx.brain, groups, pairs):
        plan = torch.stack(
            [
                adaptation.schedule(ctx.chem, seed, args.steps, args.food_interval, plant_energy=args.plant_energy)
                for seed in part
            ]
        )
        inputs = states, repeat_seeds(genomes, len(part)), plan.repeat_interleave(groups, dim=0)
        batches.append(run_chunked(ctx.run, inputs, capacity))
    reserve, alive, reached, food, meals, best, net = (np.concatenate(xs) for xs in zip(*batches, strict=True))
    fitness = reserve.reshape(len(seeds), -1).mean(axis=0, dtype=np.float64)
    return fitness, dict(
        fitness_mean=float(fitness.mean()),
        fitness_best=float(fitness.max()),
        alive_frac=float(alive.mean() / args.steps),
        reached_change_frac=float(reached.mean()),
        post_energy_frac=float(reserve.mean()),
        post_food=float(food.mean()),
        post_meals=float(meals.mean()),
        post_best_food_frac=float(best.sum() / max(1, meals.sum())),
        net_energy=float(net.mean()),
    )


def measure(ctx, genomes, seeds, keys):
    args = ctx.args
    if args.sparse_synapses:
        genomes = _pack(ctx.brain, genomes)
    if getattr(args, "curriculum", None) == "ecosystem":
        return ecosystem_scores(ctx, genomes, seeds, keys)
    choices, starts = paired_choices(ctx, genomes, seeds, keys)
    memory, coverage = score_choices(choices, starts)
    pairs = list(zip(seeds, keys, strict=True))
    food, alive = ctx.forage.episode(ctx.brain, genomes, pairs)
    survival = alive.mean(axis=0, dtype=np.float64).reshape(-1) / args.forage_steps
    fitness = memory + args.forage_weight * survival
    row = dict(
        memory_score=float(memory.mean()),
        paired_coverage=coverage,
        safe_choices=int((choices > 0).sum()),
        toxic_choices=int((choices < 0).sum()),
        color_periods=args.color_periods,
        forage_alive_frac=float(survival.mean()),
        forage_food=float(food.mean()),
        fitness_mean=float(fitness.mean()),
        fitness_best=float(fitness.max()),
    )
    return fitness, row


def train_step(ctx, gen, genomes):
    """Score the population on `seeds` worlds, then the finalists on `finalist_seeds` new worlds."""
    a = ctx.args
    seeds, keys = zip(*train_worlds(a.seed, gen, a.seeds, a.finalist_seeds, 10000), strict=True)
    batch = grouped(genomes, a.pop // a.agents_per_world, a.agents_per_world)
    first, row = measure(ctx, batch, seeds[: a.seeds], keys[: a.seeds])
    cost = layer_cost(a, genomes, lifetime=True)
    charged = cost.any()
    if charged:
        # Resolve ties at the precision used by elite selection and the saved population.
        first = (first - cost).astype(np.float32)
    row.update(fitness_mean=float(first.mean()), fitness_best=float(first.max()))
    if not a.finalists:
        return first, row
    # In rank order the best genomes would compete with each other for food in one world.
    finalists = top_genomes(first, a.finalists)[population_order(a.seed, gen, a.finalists)]
    batch = grouped(tree_map(lambda x: x[finalists], genomes), a.finalists // a.agents_per_world, a.agents_per_world)
    second, _ = measure(ctx, batch, seeds[a.seeds :], keys[a.seeds :])
    if charged:
        second = (second - cost[finalists]).astype(np.float32)
    fitness = finalist_fitness(first, second, finalists, (a.seeds, a.finalist_seeds))
    swaps = np.setdiff1d(top_genomes(fitness, a.elites), top_genomes(first, a.elites)).size
    # The new worlds did not choose the finalists, so their mean has no selection bias.
    row.update(fitness_best=float(fitness.max()), fitness_finalist_mean=float(second.mean()), finalist_swaps=int(swaps))
    return fitness, row


def evaluate_best(ctx, gen, best_single, genomes):
    args = ctx.args
    batch = single_grouped(best_single, args.agents_per_world, 1)
    seeds = list(range(20000, 20000 + args.eval_seeds))
    scores, row = measure(ctx, batch, seeds, eval_keys(args.seed, args.eval_seeds))
    metrics = {f"eval_{k}": v for k, v in row.items()}
    meta = dict(gen=gen, seed=args.seed, **metrics)
    if args.sparse_synapses:
        meta["float_slots"] = ctx.brain.slots
    return CheckpointOutcome(metrics, (float(scores.mean()),), metrics, meta)


def finalize(ctx, result, writer):
    """Score the saved checkpoint and the last champion on the holdout worlds (ADR 0026 rule 4).

    Validation can keep the starting genome as the checkpoint. Only the last champion then shows what selection did.
    """
    args = ctx.args
    if not args.holdout_seeds:
        return result
    seeds, keys = zip(*holdout_pairs(args.holdout_seeds), strict=True)

    def score(genome, prefix):
        _, row = measure(ctx, single_grouped(genome, args.agents_per_world, 1), seeds, keys)
        return {f"{prefix}_{k}": v for k, v in row.items()}

    outcome = score(result.last_best_single, "final_holdout")
    if "write" in result.last_best_single and args.curriculum != "ecosystem":
        outcome.update(score(memory_off(result.last_best_single), "final_holdout_memory_off"))
    with checkpoint_brain(ctx, result):
        outcome.update(score(result.best_single, "holdout"))
    return replace(result, holdout_outcome=outcome)


def build_summary(ctx, result, started):
    args = ctx.args
    data = dict(
        stage2_pass=None,
        best_gen=int(result.best_gen),
        curriculum=args.curriculum,
        seed=args.seed,
        pop=args.pop,
        gens=args.gens,
        steps=args.steps,
        agents_per_world=args.agents_per_world,
        init_genome=str(args.init_genome) if args.init_genome else None,
        elapsed_s=round(time.perf_counter() - started, 1),
    )
    for prefix, row in (("best", result.best_payload), ("final", result.last_payload)):
        data.update({prefix + "_" + k: v for k, v in row.items()})
    line = f"stage2_pass=unverified best_gen={result.best_gen}"
    if args.curriculum == "ecosystem":
        data.update(food_interval=args.food_interval, extra_food_density=args.extra_food_density)
        line += f" reserve={data['best_eval_post_energy_frac']:.3f} alive={data['best_eval_alive_frac']:.3f}"
    else:
        data.update(
            color_periods=args.color_periods,
            meal_rest=args.meal_rest,
            forage_steps=args.forage_steps,
            forage_weight=args.forage_weight,
        )
        line += f" memory={data['best_eval_memory_score']:.3f}"
    if result.holdout_outcome:
        data.update(result.holdout_outcome, holdout_seeds=args.holdout_seeds)
        line += f" holdout_fitness={data['holdout_fitness_mean']:.3f}"
        line += f" final_holdout_fitness={data['final_holdout_fitness_mean']:.3f}"
    return data, line


def format_row(row):
    growth = ""
    if "hidden_capacity" in row:
        growth = f" hidden={row['hidden_mean']:.1f}/{row['hidden_capacity']}"
        growth += f" layers={row['residual_layers']} slots={row['sparse_slots']}"
    if "post_energy_frac" in row:
        return (
            f"gen {row['gen']} reserve={row['post_energy_frac']:.3f} alive={row['alive_frac']:.3f}"
            f" reached={row['reached_change_frac']:.3f} best_food={row['post_best_food_frac']:.3f}"
            f" fitness={row['fitness_mean']:.3f}{growth}"
        )
    return (
        f"gen {row['gen']} memory={row['memory_score']:.3f} forage={row['forage_alive_frac']:.3f}"
        f" coverage={row['paired_coverage']:.3f} fitness={row['fitness_mean']:.3f}{growth}"
    )
