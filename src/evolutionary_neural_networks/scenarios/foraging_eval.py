"""Evaluate Stage 1 foraging runs with optional learning-off, end-of-run holdout, and shared-world competition."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_init_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.scripted import RandomAgent, ReactiveForager
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.chunked_rollout import ChunkedRollout
from evolutionary_neural_networks.scenarios.competitive_eval import (
    DEFAULT_EVAL_MODE,
    evaluate_shared_population,
    find_candidate_index,
    shared_world_config,
)
from evolutionary_neural_networks.scenarios.environments import (
    SPAWN_LAYOUTS,
    EnvironmentMix,
    cluster_spawns,
    safe_spawn_cells,
    spread_spawns,
)
from evolutionary_neural_networks.scenarios.foraging_summary import build_summary, judge_pass
from evolutionary_neural_networks.scenarios.placement import population_order, restore_order, slot_order
from evolutionary_neural_networks.scenarios.selection import foraging_rank_inputs, rank_scores
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    eval_keys,
    grouped,
    single_grouped,
    train_keys,
    train_world_seeds,
    world_config,
)
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    initial_population,
)

EVAL_SEED_BASE = 10_000
TRAIN_SEED_MOD = 10_000
# Holdout worlds start at the worlds of the 2026-12-16 shared holdout report. Train and eval seeds stay below them.
HOLDOUT_SEED_BASE = 31_000
# Target this many worlds per seed batch and cap each rollout at this size, even for a single oversized seed.
MAX_WORLDS = 64  # Match the default Stage 1 training rollout for JIT reuse.


def _seed_slices(seeds: int, worlds_per_seed: int):
    """Keep each seed's group count intact because it determines the random key split."""
    batch = max(1, MAX_WORLDS // worlds_per_seed)
    for start in range(0, seeds, batch):
        yield slice(start, start + batch)


def _tile_groups(grouped_genomes, seeds: int):
    """Repeat genome groups in seed-major order."""

    def tile(x):
        expanded = jnp.broadcast_to(x, (seeds,) + x.shape)
        return expanded.reshape((seeds * x.shape[0],) + x.shape[1:])

    return jax.tree.map(tile, grouped_genomes)


def checkpoint_key(eval_food_plastic: float) -> tuple[float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (float(eval_food_plastic),)


def spawn_pos(cells, chem, count: int, layout: str = "spread", seed: int = 0) -> np.ndarray:
    """Return `count` safe spawn cells: spread evenly, or clustered around an anchor drawn from `seed`."""
    if layout not in SPAWN_LAYOUTS:
        raise ValueError(f"unknown spawn layout {layout!r}; choices: {', '.join(SPAWN_LAYOUTS)}")
    spots = safe_spawn_cells(cells, chem, count)
    if layout == "cluster":
        return cluster_spawns(spots, count, seed)
    return spread_spawns(spots, count)


class ForagingEvaluator:
    """Runs grouped genomes over seeded worlds of an environment mix and reduces episode metrics.

    `worlds` picks the environment of each world seed, and `spawn` is a layout from `SPAWN_LAYOUTS` (ADR 0024).
    """

    def __init__(
        self, chem, world_cfg: WorldConfig, steps: int, worlds: EnvironmentMix | None = None, spawn: str = "spread"
    ):
        self._chem = chem
        self._cfg = world_cfg
        self._steps = int(steps)
        self._worlds = EnvironmentMix() if worlds is None else worlds
        self._spawn = spawn
        self._rollout = ChunkedRollout(chem, world_cfg, steps)

    def take_stats(self) -> dict:
        """Return the rollout compile time and step counts since the last call, then reset them."""
        return self._rollout.take_stats()

    def _seed_worlds(self, seed_keys, brain, groups: int, slot_orders=None):
        """Build stacked states for all seeds under one traced-spawn jit."""
        cells_list, spawns, keys = [], [], []
        for index, (seed, key) in enumerate(seed_keys):
            cells = self._worlds.build(self._cfg.grid, self._chem, int(seed))
            cells_list.append(cells)
            spawn = spawn_pos(cells, self._chem, int(self._cfg.max_agents), self._spawn, int(seed))
            spawns.append(spawn if slot_orders is None else spawn[slot_orders[index]])
            keys.append(key)
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells_list)
        spawn_batch = jnp.asarray(np.stack(spawns), jnp.int32)
        return build_batched_states(self._cfg, self._chem, brain, cells_batch, spawn_batch, jnp.stack(keys), groups)

    def _food_alive(self, brain, states, genomes):
        """Roll out flat worlds in batches of at most `MAX_WORLDS`; return per-world (food, alive) sums."""
        foods, alives = [], []
        total = int(jax.tree.leaves(states)[0].shape[0])
        for start in range(0, total, MAX_WORLDS):
            stop = min(start + MAX_WORLDS, total)

            def sub(x, start=start, stop=stop):
                return x[start:stop]

            food, alive = self._rollout.food_alive(brain, jax.tree.map(sub, states), jax.tree.map(sub, genomes))
            foods.append(food)
            alives.append(alive)
        return np.concatenate(foods), np.concatenate(alives)

    def episode(self, brain, grouped_genomes, seed_keys: list[tuple[int, object]], slot_orders=None):
        """Return `(food, alive_steps)` arrays of shape `(seeds, groups, agents)`.

        `slot_orders` holds one permutation for each seed: agent slot `k` starts at spawn cell `order[k]`.
        """
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        seeds = len(seed_keys)
        foods, alives = [], []
        for part in _seed_slices(seeds, groups):
            orders = None if slot_orders is None else slot_orders[part]
            food, alive = self._episode_batch(brain, grouped_genomes, groups, seed_keys[part], orders)
            foods.append(food)
            alives.append(alive)
        shape = (seeds, groups, int(self._cfg.max_agents))
        return np.concatenate(foods).reshape(shape), np.concatenate(alives).reshape(shape)

    def _episode_batch(self, brain, grouped_genomes, groups, seed_keys, slot_orders):
        """Return flat per-world (food, alive steps) arrays for one seed batch.

        Device arrays stay local so they can be released before the next build.
        """
        states = self._seed_worlds(seed_keys, brain, groups, slot_orders)
        return self._food_alive(brain, states, _tile_groups(grouped_genomes, len(seed_keys)))

    def episode_pair_mean(self, brain, grouped_a, grouped_b, seed_keys) -> tuple[float, float]:
        """Return mean per-agent food for each genome set, evaluated one seed batch at a time."""
        groups = int(jax.tree.leaves(grouped_a)[0].shape[0])
        plastic, knockout = [], []
        for part in _seed_slices(len(seed_keys), 2 * groups):
            a, b = self._paired_food(brain, grouped_a, grouped_b, groups, seed_keys[part])
            plastic.append(a)
            knockout.append(b)
        return float(np.concatenate(plastic).mean()), float(np.concatenate(knockout).mean())

    def _paired_food(self, brain, grouped_a, grouped_b, groups, seed_keys):
        """Return both conditions' food arrays so a short final batch has the correct weight."""
        seeds = len(seed_keys)
        states = self._seed_worlds(seed_keys, brain, groups)
        both_states = jax.tree.map(lambda x: jnp.concatenate([x, x], axis=0), states)

        genomes = jax.tree.map(
            lambda a, b: jnp.concatenate([a, b], axis=0), _tile_groups(grouped_a, seeds), _tile_groups(grouped_b, seeds)
        )
        food, _alive = self._food_alive(brain, both_states, genomes)
        half = seeds * groups
        return food[:half], food[half:]


def holdout_pairs(count: int) -> list[tuple[int, object]]:
    """Return the `(world seed, key)` pairs of the first `count` holdout worlds (ADR 0026 rule 4).

    The seeds and the keys do not depend on the run seed, so all runs report on the same worlds.
    Selection must not read a score from these worlds.
    """
    keys = list(jax.random.split(jax.random.PRNGKey(HOLDOUT_SEED_BASE), int(count)))
    return list(zip([HOLDOUT_SEED_BASE + i for i in range(int(count))], keys, strict=True))


def _eval_mean_food(evaluator: ForagingEvaluator, brain, grouped_genomes, seed_keys) -> float:
    """Mean per-agent episode food over seeds and agents for grouped genomes."""
    food, _alive = evaluator.episode(brain, grouped_genomes, seed_keys)
    return float(food.mean())


def _timed(evaluator: ForagingEvaluator, phase: str, run):
    """Return `run()` and the phase timings: wall time, rollout compile time, and the fraction of steps run.

    The fraction is below 1 when rollouts stopped early because every body of a batch was dead.
    """
    evaluator.take_stats()
    started = time.perf_counter()
    result = run()
    stats = evaluator.take_stats()
    planned = stats["steps_planned"]
    return result, {
        f"{phase}_s": round(time.perf_counter() - started, 2),
        f"{phase}_compile_s": round(stats["compile_s"], 2),
        f"{phase}_steps_frac": round(stats["steps_run"] / planned, 4) if planned else 1.0,
    }


def _baselines(evaluator: ForagingEvaluator, agents_per_world: int, eval_pairs):
    """Run both curriculum controls before starting evolution."""
    random_grouped = jnp.zeros((1, agents_per_world), jnp.float32)
    random_food = _eval_mean_food(evaluator, RandomAgent(), random_grouped, eval_pairs)
    cfg = getattr(evaluator, "_cfg", None)
    reactive = ReactiveForager(vision_rays=bool(getattr(getattr(cfg, "body", None), "vision_rays", False)))
    params = single_grouped(reactive.default_params(), agents_per_world, 1)
    reactive_food = _eval_mean_food(evaluator, reactive, params, eval_pairs)
    return random_food, "matter.scripted.RandomAgent", reactive_food


def setup(args: RunOptions, chem):
    """Build the Stage 1 brain, evaluator, baselines, and starting population."""
    default_brain_cfg = matter_brain_config(
        retina_out_channels=int(getattr(args, "retina_channels", 2)),
        retina_evolve=bool(getattr(args, "evolve_retina", False)),
        retina_init_channels=int(getattr(args, "retina_init_channels", 2)),
        salience_far_heads=int(getattr(args, "salience_far_heads", 0)),
        salience_near_heads=int(getattr(args, "salience_near_heads", 0)),
        salience_far_rays=bool(getattr(args, "salience_far_rays", True)),
        init_conns=int(getattr(args, "init_conns", 16)),
    )
    init_genome, brain_cfg = load_init_genome(getattr(args, "init_genome", None), default_brain_cfg)
    brain = GrowingBrain(brain_cfg)
    world_cfg = world_config(args)
    worlds = EnvironmentMix.from_options(args.environment, args.region_side, args.region_biomes)
    evaluator = ForagingEvaluator(chem, world_cfg, args.steps, worlds, args.spawn)
    shared_evaluator = (
        ForagingEvaluator(
            chem, shared_world_config(world_cfg, args.pop, args.eval_grid), args.steps, worlds, args.spawn
        )
        if args.eval_mode == "shared"
        else None
    )
    groups = args.pop // args.agents_per_world
    keys = eval_keys(args.seed, args.eval_seeds)
    eval_pairs = list(zip([EVAL_SEED_BASE + i for i in range(args.eval_seeds)], keys, strict=True))
    baselines, baseline_timings = _timed(
        evaluator, "baseline", lambda: _baselines(evaluator, args.agents_per_world, eval_pairs)
    )
    random_food, random_name, reactive_food = baselines
    mutate = growing_mutator(brain_cfg)
    genomes = initial_population(brain, init_genome, args.pop, args.seed, mutate, args.mut_std)
    return SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        evaluator=evaluator,
        shared_evaluator=shared_evaluator,
        groups=groups,
        eval_pairs=eval_pairs,
        holdout_pairs=holdout_pairs(args.holdout_seeds),
        random_food=random_food,
        random_name=random_name,
        reactive_food=reactive_food,
        baseline_timings=baseline_timings,
        mutate=mutate,
        genomes=genomes,
        h_max=brain_cfg.hidden_max,
    )


def _placed_episode(ctx, gen: int, genomes, train_pairs):
    """Run a generation with ADR 0026 random placement; return `(food, alive)` in population order.

    The population order of the generation decides the world groups, and each world seed
    draws its own spawn slot order, so no genome keeps a spawn cell or a set of neighbors.
    """
    args = ctx.args
    order = population_order(args.seed, gen, args.pop)
    slots = [slot_order(args.seed, gen, seed, args.agents_per_world) for seed, _key in train_pairs]
    placed = jax.tree.map(lambda x: x[order], genomes)
    food, alive = ctx.evaluator.episode(
        ctx.brain, grouped(placed, ctx.groups, args.agents_per_world), train_pairs, slot_orders=slots
    )
    shape = food.shape
    return tuple(restore_order(x.reshape(shape[0], -1), order).reshape(shape) for x in (food, alive))


def train_step(ctx, gen: int, genomes):
    """Run one Stage 1 generation; return `(fitness, history row metrics)`.

    In the `memory` selection mode (ADR 0026) placement is random and the fitness is the
    rank score of each genome across the train seeds. The row keeps the raw food and fitness.
    """
    args = ctx.args
    memory_mode = args.selection == "memory"
    train_seeds = train_world_seeds(args.seed, gen, args.seeds, TRAIN_SEED_MOD)
    train_pairs = list(zip(train_seeds, train_keys(args.seed, gen, args.seeds), strict=True))
    if memory_mode:
        (food, alive), timings = _timed(ctx.evaluator, "train", lambda: _placed_episode(ctx, gen, genomes, train_pairs))
    else:
        grouped_genomes = grouped(genomes, ctx.groups, args.agents_per_world)
        (food, alive), timings = _timed(
            ctx.evaluator, "train", lambda: ctx.evaluator.episode(ctx.brain, grouped_genomes, train_pairs)
        )
    food_per = food.mean(axis=0).reshape(-1)
    alive_per = alive.mean(axis=0).reshape(-1)
    fitness = food_per + args.survival_weight * alive_per
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "fitness_mean": float(fitness.mean()),
        "fitness_best": float(fitness.max()),
        "alive_frac": float((alive_per / args.steps).mean()),
        **timings,
    }
    if memory_mode:
        gated = foraging_rank_inputs(food, alive, args.survival_weight)
        fitness = rank_scores(gated.reshape(len(train_pairs), -1))
    return fitness, row


def _score_worlds(ctx, gen: int, best_single, genomes, pairs, *, phase: str, prefix: str, candidate_idx=None):
    """Score a candidate (or full population in shared mode) on `pairs`, returning `(metrics, timings)`."""
    args = ctx.args
    run_knockout = bool(getattr(args, "run_knockout", False))
    if getattr(args, "eval_mode", DEFAULT_EVAL_MODE) == "shared":
        idx = find_candidate_index(genomes, best_single) if candidate_idx is None else candidate_idx
        runner = ctx.shared_evaluator
        return _timed(
            runner,
            phase,
            lambda: evaluate_shared_population(
                runner,
                ctx.brain,
                genomes,
                pairs,
                run_seed=args.seed,
                gen=gen,
                survival_weight=getattr(args, "survival_weight", 0.0),
                steps=getattr(args, "steps", 1),
                candidate_idx=idx,
                run_knockout=run_knockout,
                prefix=prefix,
            ),
        )
    plastic_single = single_grouped(best_single, args.agents_per_world, ctx.groups)
    if run_knockout:
        knockout_single = single_grouped(learning_off(best_single), args.agents_per_world, ctx.groups)
        (plastic, knockout), timings = _timed(
            ctx.evaluator,
            phase,
            lambda: ctx.evaluator.episode_pair_mean(ctx.brain, plastic_single, knockout_single, pairs),
        )
        return {f"{prefix}_food_plastic": plastic, f"{prefix}_food_knockout": knockout}, timings
    plastic, timings = _timed(
        ctx.evaluator, phase, lambda: _eval_mean_food(ctx.evaluator, ctx.brain, plastic_single, pairs)
    )
    return {f"{prefix}_food_plastic": plastic}, timings


def evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome on validation seeds, with optional knockout and per-eval holdout."""
    args = ctx.args
    foods, timings = _score_worlds(ctx, gen, best_single, genomes, ctx.eval_pairs, phase="validation", prefix="eval")
    eval_plastic = foods["eval_food_plastic"]
    eval_knockout = foods.get("eval_food_knockout")
    payload: tuple = (eval_plastic, eval_knockout)
    if ctx.holdout_pairs and getattr(args, "holdout_every_eval", False):
        holdout, holdout_timings = _score_worlds(
            ctx, gen, best_single, genomes, ctx.holdout_pairs, phase="holdout", prefix="holdout"
        )
        foods.update(holdout)
        timings.update(holdout_timings)
        payload = (eval_plastic, eval_knockout, holdout["holdout_food_plastic"], holdout.get("holdout_food_knockout"))
    controls = ["plastic", "learning_off"] if eval_knockout is not None else ["plastic"]
    eval_mode = getattr(args, "eval_mode", DEFAULT_EVAL_MODE)
    meta = {
        "gen": gen,
        **foods,
        "eval_mode": eval_mode,
        "controls_measured": controls,
        "random_food": ctx.random_food,
        "seed": args.seed,
    }
    return CheckpointOutcome(
        row_updates=foods, key=checkpoint_key(eval_plastic), payload=payload, checkpoint_meta=meta, timings=timings
    )


def finalize(ctx, result, writer):
    """Score the winning checkpoint once on holdout seeds after selection ends (#276)."""
    if (
        result is None
        or not getattr(ctx, "holdout_pairs", ())
        or getattr(getattr(ctx, "args", None), "holdout_every_eval", False)
        or result.best_single is None
    ):
        return result
    holdout, timings = _score_worlds(
        ctx,
        int(result.best_gen or 0),
        result.best_single,
        result.best_genomes,
        ctx.holdout_pairs,
        phase="holdout",
        prefix="holdout",
        candidate_idx=result.best_idx,
    )
    outcome = {**holdout, **timings}
    updated_meta = None if result.best_meta is None else {**result.best_meta, **holdout}
    if writer is not None and updated_meta is not None:
        writer.save_checkpoint(result.best_single, ctx.brain_cfg, updated_meta)
    return replace(result, holdout_outcome=outcome, best_meta=updated_meta)


__all__ = [
    "EVAL_SEED_BASE",
    "HOLDOUT_SEED_BASE",
    "MAX_WORLDS",
    "TRAIN_SEED_MOD",
    "ForagingEvaluator",
    "build_summary",
    "checkpoint_key",
    "evaluate_best",
    "finalize",
    "holdout_pairs",
    "judge_pass",
    "setup",
    "spawn_pos",
    "train_step",
]
