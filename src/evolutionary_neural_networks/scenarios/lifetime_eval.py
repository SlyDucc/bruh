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
from evolutionary_neural_networks.scenarios.foraging_eval import ForagingEvaluator
from evolutionary_neural_networks.scenarios.population import stage_start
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
from evolutionary_neural_networks.scenarios.stage_runner import CheckpointOutcome, stage_context
from evolutionary_neural_networks.scenarios.tasks.lifetime import layouts_for, make_rollout, schedule
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells


def setup(args):
    if args.resume_population and args.population.state["arguments"].get("curriculum") != "lifetime":
        raise ValueError("Use --init-population to discard the original Stage 2 fitness scores.")
    chem = compile_catalog()
    init, config = stage_start(args, matter_brain_config())
    brain = GrowingBrain(config)
    cfg = world_config(args)
    forage_cfg = world_config(replace(args, grid=args.grid if args.smoke else (32, 16, 32)))
    worlds = EnvironmentMix.from_options("ecosystem" if args.smoke else "arid,ecosystem,forest,highlands,wetland")
    return stage_context(
        args,
        brain,
        config,
        init,
        chem=chem,
        cfg=cfg,
        run=make_rollout(chem, brain, cfg, args.steps),
        forage=ForagingEvaluator(chem, forage_cfg, args.forage_steps, worlds),
    )


def paired_choices(ctx, genomes, seeds, keys):
    """Duplicate already initialized states so only the hidden reward rule differs within a pair."""
    args = ctx.args
    groups = jax.tree.leaves(genomes)[0].shape[0]
    worlds = [build_stage2_cells(ctx.cfg.grid, ctx.chem, s, args.agents_per_world) for s in seeds]
    cells, spawn = zip(*worlds, strict=True)
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells)
    states = build_batched_states(ctx.cfg, ctx.chem, ctx.brain, batch, jnp.stack(spawn), jnp.stack(keys), groups)
    rules, colors = zip(*(schedule(s, args.trials) for s in seeds), strict=True)
    layouts = [layouts_for(c, p, s, args.trials) for (c, p), s in zip(worlds, seeds, strict=True)]

    def duplicate(x):
        return jnp.concatenate([x, x])

    def expand(xs):
        return jnp.repeat(jnp.asarray(np.stack(xs)), groups, axis=0)

    rule = expand(rules)
    inputs = (
        jax.tree.map(duplicate, states),
        repeat_seeds(genomes, 2 * len(seeds)),
        jnp.concatenate([rule, ~rule]),
        duplicate(expand(colors)),
        duplicate(expand(layouts)),
    )
    (choices,) = run_chunked(ctx.run, inputs, 64)
    return choices.reshape(2, len(seeds), groups, args.trials, args.agents_per_world), np.stack(rules)


def score_choices(choices, rules):
    """Score first meals only after both histories sampled the current rule in an earlier trial."""
    seen = np.zeros_like(choices[0, :, :, 0], dtype=bool)
    total = np.zeros_like(seen, dtype=np.float32)
    eligible = np.zeros(len(rules), dtype=int)
    scored = np.zeros_like(total)
    for i in range(choices.shape[3]):
        if i:
            same = rules[:, i] == rules[:, i - 1]
            seen &= same[:, None, None]
            eligible += same
        pair = choices[:, :, :, i, :]
        sampled = (pair != 0).all(axis=0)
        scored += seen & sampled
        total += np.where(seen & sampled, pair.mean(axis=0), 0)
        seen |= sampled
    denominator = eligible[:, None, None]
    return (total / denominator).mean(axis=0).reshape(-1), float((scored / denominator).mean())


def measure(ctx, genomes, seeds, keys):
    args = ctx.args
    choices, rules = paired_choices(ctx, genomes, seeds, keys)
    memory, coverage = score_choices(choices, rules)
    pairs = list(zip(seeds, keys, strict=True))
    food, alive = ctx.forage.episode(ctx.brain, genomes, pairs)
    survival = alive.mean(axis=0).reshape(-1) / args.forage_steps
    fitness = memory + args.forage_weight * survival
    row = dict(
        memory_score=float(memory.mean()),
        paired_coverage=coverage,
        safe_choices=int((choices > 0).sum()),
        toxic_choices=int((choices < 0).sum()),
        missed_choices=int((choices == 0).sum()),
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
    return CheckpointOutcome(metrics, (float(scores.mean()),), metrics, dict(gen=gen, seed=args.seed, **metrics))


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
        elapsed_s=round(time.perf_counter() - started, 1),
    )
    for prefix, row in (("best", result.best_payload), ("final", result.last_payload)):
        data.update({prefix + "_" + k: v for k, v in row.items()})
    return data, f"stage2_pass=unverified best_gen={result.best_gen} memory={data['best_eval_memory_score']:.3f}"


def format_row(row):
    return (
        f"gen {row['gen']} memory={row['memory_score']:.3f} forage={row['forage_alive_frac']:.3f}"
        f" coverage={row['paired_coverage']:.3f} fitness={row['fitness_mean']:.3f}"
    )
