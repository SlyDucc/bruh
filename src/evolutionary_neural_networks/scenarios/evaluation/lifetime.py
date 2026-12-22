"""Select for food choices after experience and for survival in ordinary Stage 1 worlds."""

import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.evolution.capacity import Capacity
from evolutionary_neural_networks.scenarios.evolution.mutation_probe import record_probe
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.stage_runner import CheckpointOutcome, stage_context
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    eval_keys,
    grouped,
    repeat_seeds,
    run_chunked,
    single_grouped,
    train_keys,
    train_world_seeds,
    world_config,
)
from evolutionary_neural_networks.scenarios.tasks.lifetime import make_rollout, schedule
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells

# Both reward rules of a default generation (64 genomes, 4 agents per world, 4 seeds) fit in one launch.
# Fewer launches repeat less fixed cost per step. Lower this if a large brain does not fit in device memory.
MAX_WORLDS = 128


def forage_world(grid, smoke: bool) -> tuple[tuple[int, int, int], str]:
    """Return the grid and environment mix of the foraging part. The stage grid is only the color choice arena."""
    if smoke:
        return tuple(grid), "ecosystem"
    return (32, 16, 32), "arid,ecosystem,forest,highlands,wetland"


def setup(args):
    if args.resume_population and "color_periods" not in args.population.state["arguments"]:
        raise ValueError("Use --init-population to discard the original Stage 2 fitness scores.")
    chem = compile_catalog()
    init, config = stage_start(args, matter_brain_config())
    brain = GrowingBrain(config)
    cfg = world_config(args)
    forage_grid, environment = forage_world(args.grid, args.smoke)
    forage_cfg = world_config(replace(args, grid=forage_grid))
    worlds = EnvironmentMix.from_options(environment)
    ctx = stage_context(
        args,
        brain,
        config,
        init,
        probe=record_probe(chem, cfg.body) if args.mutation_effect else None,
        chem=chem,
        cfg=cfg,
        run=make_rollout(chem, brain, cfg, args.steps),
        forage=ForagingEvaluator(chem, forage_cfg, args.forage_steps, worlds),
    )

    def rebuild(updated):
        ctx.brain, ctx.brain_cfg, ctx.h_max = updated, updated.config, updated.h_max
        ctx.run = make_rollout(chem, updated, cfg, args.steps)
        ctx.forage = ForagingEvaluator(chem, forage_cfg, args.forage_steps, worlds)

    if args.auto_grow or args.sparse_synapses or args.scale_connections:
        ctx.capacity = Capacity(args, config, rebuild)
    return ctx


@jax.jit(static_argnums=0)
def _pack(brain, genomes):
    return jax.vmap(jax.vmap(brain.prepare))(genomes)


def paired_choices(ctx, genomes, seeds, keys):
    """Duplicate already initialized states so only the hidden reward rule differs within a pair."""
    args = ctx.args
    groups = jax.tree.leaves(genomes)[0].shape[0]
    worlds = [build_stage2_cells(ctx.cfg.grid, ctx.chem, s, args.agents_per_world) for s in seeds]
    cells, spawn = zip(*worlds, strict=True)
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells)
    states = build_batched_states(ctx.cfg, ctx.chem, ctx.brain, batch, jnp.stack(spawn), jnp.stack(keys), groups)
    starts, rules, colors = zip(*(schedule(s, args.color_periods, args.steps) for s in seeds), strict=True)

    def duplicate(x):
        return jnp.concatenate([x, x])

    def expand(xs):
        return jnp.repeat(jnp.asarray(np.stack(xs)), groups, axis=0)

    rule = expand(rules)
    inputs = (
        jax.tree.map(duplicate, states),
        repeat_seeds(genomes, 2 * len(seeds)),
        duplicate(expand(starts)),
        jnp.concatenate([rule, ~rule]),
        duplicate(expand(colors)),
    )
    choices, alive = run_chunked(ctx.run, inputs, MAX_WORLDS)
    if not alive.all():
        raise RuntimeError("Lifetime assay lost an agent")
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


def measure(ctx, genomes, seeds, keys):
    args = ctx.args
    if getattr(args, "sparse_synapses", False):
        genomes = _pack(ctx.brain, genomes)
    choices, starts = paired_choices(ctx, genomes, seeds, keys)
    memory, coverage = score_choices(choices, starts)
    pairs = list(zip(seeds, keys, strict=True))
    food, alive = ctx.forage.episode(ctx.brain, genomes, pairs)
    survival = alive.mean(axis=0).reshape(-1) / args.forage_steps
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
    a = ctx.args
    seeds = train_world_seeds(a.seed, gen, a.seeds, 10000)
    batch = grouped(genomes, a.pop // a.agents_per_world, a.agents_per_world)
    return measure(ctx, batch, seeds, train_keys(a.seed, gen, a.seeds))


def evaluate_best(ctx, gen, best_single, genomes):
    args = ctx.args
    batch = single_grouped(best_single, args.agents_per_world, 1)
    seeds = list(range(20000, 20000 + args.eval_seeds))
    scores, row = measure(ctx, batch, seeds, eval_keys(args.seed, args.eval_seeds))
    metrics = {f"eval_{k}": v for k, v in row.items()}
    meta = dict(gen=gen, seed=args.seed, **metrics)
    if getattr(args, "sparse_synapses", False):
        meta["float_slots"] = ctx.brain.slots
    return CheckpointOutcome(metrics, (float(scores.mean()),), metrics, meta)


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
        color_periods=args.color_periods,
        forage_steps=args.forage_steps,
        forage_weight=args.forage_weight,
        init_genome=str(args.init_genome) if args.init_genome else None,
        elapsed_s=round(time.perf_counter() - started, 1),
    )
    for prefix, row in (("best", result.best_payload), ("final", result.last_payload)):
        data.update({prefix + "_" + k: v for k, v in row.items()})
    return data, f"stage2_pass=unverified best_gen={result.best_gen} memory={data['best_eval_memory_score']:.3f}"


def format_row(row):
    growth = ""
    if "hidden_capacity" in row:
        growth = f" hidden={row['hidden_mean']:.1f}/{row['hidden_capacity']} slots={row['sparse_slots']}"
    return (
        f"gen {row['gen']} memory={row['memory_score']:.3f} forage={row['forage_alive_frac']:.3f}"
        f" coverage={row['paired_coverage']:.3f} fitness={row['fitness_mean']:.3f}{growth}"
    )
