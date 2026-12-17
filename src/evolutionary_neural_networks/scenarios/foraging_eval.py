"""Evaluate Stage 1 foraging runs with matched plastic and knockout conditions."""

from __future__ import annotations

import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.scripted import RandomAgent, ReactiveForager
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.chunked_rollout import ChunkedRollout
from evolutionary_neural_networks.scenarios.environments import (
    SPAWN_LAYOUTS,
    EnvironmentMix,
    cluster_spawns,
    safe_spawn_cells,
    spread_spawns,
)
from evolutionary_neural_networks.scenarios.placement import population_order, restore_order, slot_order
from evolutionary_neural_networks.scenarios.selection import rank_scores
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    grouped,
    single_grouped,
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


def judge_pass(best_food: float, best_knockout: float, random_food: float) -> bool:
    """Stage 1 pass bar, judged on the best checkpoint metrics."""
    return bool(best_food > 0 and best_food >= 3.0 * random_food and best_knockout < best_food)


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
    reactive = ReactiveForager()
    params = single_grouped(reactive.default_params(), agents_per_world, 1)
    reactive_food = _eval_mean_food(evaluator, reactive, params, eval_pairs)
    return random_food, "matter.scripted.RandomAgent", reactive_food


def setup(args: RunOptions, chem):
    """Build the Stage 1 brain, evaluator, baselines, and starting population."""
    brain_cfg = matter_brain_config()
    brain = GrowingBrain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(args.grid[0], args.grid[1], args.grid[2]),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
        fluid_flow=args.fluid_flow,
    )
    worlds = EnvironmentMix.from_options(args.environment, args.region_side, args.region_biomes)
    evaluator = ForagingEvaluator(chem, world_cfg, args.steps, worlds, args.spawn)
    groups = args.pop // args.agents_per_world
    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_pairs = list(zip([EVAL_SEED_BASE + i for i in range(args.eval_seeds)], eval_keys, strict=True))
    baselines, baseline_timings = _timed(
        evaluator, "baseline", lambda: _baselines(evaluator, args.agents_per_world, eval_pairs)
    )
    random_food, random_name, reactive_food = baselines
    mutate = growing_mutator(brain_cfg)
    genomes = initial_population(brain, None, args.pop, args.seed, mutate, args.mut_std)
    return SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        evaluator=evaluator,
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
    train_seeds = [(args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD for s in range(args.seeds)]
    train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
    train_pairs = list(zip(train_seeds, train_keys, strict=True))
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
        fitness = rank_scores((food + args.survival_weight * alive).reshape(len(train_pairs), -1))
    return fitness, row


def evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome plastic vs knockout on eval seeds.

    The eval seeds are the validation worlds: they alone decide the saved checkpoint. With
    holdout worlds, the row, the payload, and the checkpoint metadata also carry the holdout
    food, which is the reported score and takes no part in the checkpoint key (ADR 0026 rule 4).
    """
    args = ctx.args
    plastic_single = single_grouped(best_single, args.agents_per_world, ctx.groups)
    knockout_single = single_grouped(learning_off(best_single), args.agents_per_world, ctx.groups)

    def pair_mean(pairs):
        return ctx.evaluator.episode_pair_mean(ctx.brain, plastic_single, knockout_single, pairs)

    (eval_plastic, eval_knockout), timings = _timed(ctx.evaluator, "validation", lambda: pair_mean(ctx.eval_pairs))
    foods = {"eval_food_plastic": eval_plastic, "eval_food_knockout": eval_knockout}
    if ctx.holdout_pairs:
        holdout, holdout_timings = _timed(ctx.evaluator, "holdout", lambda: pair_mean(ctx.holdout_pairs))
        foods["holdout_food_plastic"], foods["holdout_food_knockout"] = holdout
        timings.update(holdout_timings)
    return CheckpointOutcome(
        row_updates=foods,
        key=checkpoint_key(eval_plastic),
        payload=tuple(foods.values()),
        checkpoint_meta={"gen": gen, **foods, "random_food": ctx.random_food, "seed": args.seed},
        timings=timings,
    )


def build_summary(ctx, result, started: float):
    """Return the Stage 1 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    saved_eval_plastic, saved_eval_knockout, *saved_holdout = result.best_payload
    last_eval_plastic, last_eval_knockout, *last_holdout = result.last_payload
    ratio = saved_eval_plastic / ctx.random_food if ctx.random_food > 0 else float("inf")
    stage1_pass = judge_pass(saved_eval_plastic, saved_eval_knockout, ctx.random_food)
    summary = {
        "stage1_pass": stage1_pass,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen),
        "eval_food_plastic": saved_eval_plastic,
        "eval_food_knockout": saved_eval_knockout,
        "best_eval_food_plastic": saved_eval_plastic,
        "best_eval_food_knockout": saved_eval_knockout,
        "final_eval_food_plastic": last_eval_plastic,
        "final_eval_food_knockout": last_eval_knockout,
        "random_food": ctx.random_food,
        "random_baseline": ctx.random_name,
        "reactive_food": ctx.reactive_food,
        "ratio_vs_random": ratio if np.isfinite(ratio) else "inf",
        "knockout_ratio": saved_eval_knockout / saved_eval_plastic if saved_eval_plastic > 0 else None,
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": args.agents_per_world,
        "gens": args.gens,
        "steps": args.steps,
        "elapsed_s": round(time.perf_counter() - started, 1),
        **ctx.baseline_timings,
    }
    line = (
        f"stage1_pass={stage1_pass} eval_plastic={saved_eval_plastic:.3f} "
        f"eval_knockout={saved_eval_knockout:.3f} random={ctx.random_food:.3f} "
        f"ratio_vs_random={summary['ratio_vs_random']}"
    )
    if saved_holdout:
        summary.update(_holdout_summary(saved_holdout, last_holdout, len(ctx.holdout_pairs)))
        line += f" holdout_plastic={saved_holdout[0]:.3f} holdout_knockout={saved_holdout[1]:.3f}"
    return summary, line


def _holdout_summary(saved, last, seeds: int) -> dict:
    """Return the holdout fields of the summary: the reported food of the best and the final checkpoint."""
    return {
        "holdout_seeds": seeds,
        "best_holdout_food_plastic": saved[0],
        "best_holdout_food_knockout": saved[1],
        "final_holdout_food_plastic": last[0],
        "final_holdout_food_knockout": last[1],
    }
