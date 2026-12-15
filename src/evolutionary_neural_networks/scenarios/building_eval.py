"""Evaluate dam and step-up building tasks with matched placement and learning conditions."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_init_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.scripted import DamBuilder, RandomAgent, StepBuilder
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states, grouped, single_grouped
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    initial_population,
)
from evolutionary_neural_networks.scenarios.tasks.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.tasks.step_up import build_step_up_cells, make_step_up_rollout, step_up_chem

EVAL_SEED_BASE, SEED_MOD = 40_000, 10_000
MAX_WORLDS = 256


def arm_summary_fields(prefix: str, ev: dict, no_place: dict, ko: dict, flag_fields) -> dict:
    """Return one checkpoint arm's fields under `prefix_`.

    `flag_fields` pairs each suffix with its evaluator key, in order,
    between the food/alive fields and the no-place/knockout ones. An
    empty `prefix` yields plain `eval_*` keys for history rows.
    """
    lead = f"{prefix}_" if prefix else ""
    fields = {f"{lead}eval_food_plastic": ev["food"], f"{lead}eval_alive_plastic": ev["alive_steps"]}
    for suffix, key in flag_fields:
        fields[f"{lead}eval_{suffix}"] = ev[key]
    fields.update(
        {
            f"{lead}eval_food_no_place": no_place["food"],
            f"{lead}eval_alive_no_place": no_place["alive_steps"],
            f"{lead}eval_no_place_verified_frac": no_place["building_verified"],
            f"{lead}eval_food_knockout": ko["food"],
            f"{lead}eval_knockout_verified_frac": ko["building_verified"],
        }
    )
    return fields


@dataclass(frozen=True)
class BuildingTask:
    """Task-specific layout, rollout, baseline, and ordered metric names."""

    dimension: str
    build_cells: Callable
    masks: tuple[str, str]
    rollout_chem: Callable
    make_rollout: Callable
    builder: type
    builder_name: str
    flags: tuple[tuple[str, str], ...]


DAM = BuildingTask(
    dimension="breach_width",
    build_cells=build_building_cells,
    masks=("breach_mask", "garden_soil_mask"),
    rollout_chem=lambda chem: chem,
    make_rollout=lambda chem, brain, cfg, steps, meta: make_building_rollout(chem, brain, cfg, steps),
    builder=DamBuilder,
    builder_name="dam_builder",
    flags=(
        ("placed_mean", "placed"),
        ("dam_standing_frac", "dam_standing"),
        ("water_retained_frac", "water_retained"),
        ("building_verified_frac", "building_verified"),
    ),
)
STEP_UP = BuildingTask(
    dimension="ledge_height",
    build_cells=build_step_up_cells,
    masks=("apron_mask", "plateau_mask"),
    rollout_chem=step_up_chem,
    make_rollout=lambda chem, brain, cfg, steps, meta: make_step_up_rollout(chem, brain, cfg, steps, meta["top_y"]),
    builder=StepBuilder,
    builder_name="step_builder",
    flags=(
        ("placed_in_apron_mean", "placed_in_apron"),
        ("step_standing_frac", "step_standing"),
        ("reached_ledge_frac", "reached_ledge"),
        ("building_verified_frac", "building_verified"),
    ),
)


class BuildingEvaluator:
    """Build each seed once per batch and reuse rollouts across generations."""

    def __init__(self, task: BuildingTask, chem, args: RunOptions):
        self.task = task
        self._chem = chem
        grid = Config(*args.grid)
        self._steps = args.steps
        self._build_cells = partial(
            task.build_cells, grid, chem, n_bricks=args.bricks, **{task.dimension: getattr(args, task.dimension)}
        )
        self._configs = {
            place: WorldConfig(
                grid=grid,
                body=BodyConfig(inventory_size=args.inventory_size, allow_place=place),
                max_agents=1,
                physics_ticks=args.physics_ticks,
                fluid_flow=args.fluid_flow,
            )
            for place in (True, False)
        }
        self._rollouts = {}
        self._roll_chem = task.rollout_chem(chem)

    def _batch(self, schedules, brain, groups: int, allow_place: bool):
        """Prepare states, aligned masks, and a rollout with the same placement policy."""
        cells, spawns, metadata = zip(
            *(self._build_cells(int(seed), int(side)) for seed, side, _ in schedules), strict=True
        )
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells)
        spawn_batch = jnp.asarray(np.concatenate(spawns, axis=0), jnp.int32).reshape(len(schedules), -1, 3)
        keys = jnp.stack([key for _, _, key in schedules])
        cfg = self._configs[allow_place]
        states = build_batched_states(cfg, self._chem, brain, cells_batch, spawn_batch, keys, groups)
        masks = tuple(jnp.stack([meta[name] for meta in metadata]) for name in self.task.masks)
        cache_key = (id(brain), allow_place)
        if cache_key not in self._rollouts:
            self._rollouts[cache_key] = self.task.make_rollout(self._roll_chem, brain, cfg, self._steps, metadata[0])
        return states, masks, self._rollouts[cache_key]

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        seeds = len(schedules)
        states, masks, rollout = self._batch(schedules, brain, groups, True)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped_genomes)
        genomes = jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), genomes)

        def repeat_mask(mask):
            return jnp.broadcast_to(mask[:, None], (seeds, groups) + mask.shape[1:]).reshape(
                (seeds * groups,) + mask.shape[1:]
            )

        inputs = (states, genomes, *map(repeat_mask, masks))
        foods, alives, flag_rows = [], [], []
        for start in range(0, seeds * groups, MAX_WORLDS):
            stop = min(start + MAX_WORLDS, seeds * groups)

            def sub(x, start=start, stop=stop):
                return x[start:stop]

            out = rollout(*jax.tree.map(sub, inputs))
            foods.append(np.asarray(out[0], dtype=np.float32))
            alives.append(np.asarray(out[1], dtype=np.float32))
            flag_rows.append(np.stack([np.asarray(f, dtype=np.float32) for f in out[2:]], axis=-1))
        return (
            np.concatenate(foods).reshape(seeds, groups, 1),
            np.concatenate(alives).reshape(seeds, groups, 1),
            np.concatenate(flag_rows).reshape(seeds, groups, -1),
        )

    def _summarize(self, out) -> dict:
        result = {"food": float(np.asarray(out[0]).mean()), "alive_steps": float(np.asarray(out[1]).mean())}
        for (_, name), flags in zip(self.task.flags, out[2:], strict=True):
            result[name] = float(np.asarray(flags, dtype=np.float32).mean())
        return result

    def episode_worlds(self, brain, world_genomes, schedules, allow_place: bool = True) -> dict:
        states, masks, rollout = self._batch(schedules, brain, 1, allow_place)
        return self._summarize(rollout(states, world_genomes, *masks))

    def episode_worlds_pair(self, brain, genomes_a, genomes_b, schedules) -> tuple[dict, dict]:
        """Evaluate plastic and knockout genomes on identical worlds in one launch."""
        states, masks, rollout = self._batch(schedules, brain, 1, True)
        both_states, both_masks = jax.tree.map(lambda x: jnp.concatenate([x, x]), (states, masks))
        genomes = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), genomes_a, genomes_b)
        out = rollout(both_states, genomes, *both_masks)
        half = len(schedules)
        return self._summarize(tuple(x[:half] for x in out)), self._summarize(tuple(x[half:] for x in out))


def _ratio(numerator: float, denominator: float) -> float:
    """Return the causal ratio, infinite when only the numerator is positive."""
    return numerator / denominator if denominator > 0 else (float("inf") if numerator > 0 else 0.0)


def judge_pass(ev: dict, no_place: dict, ko: dict) -> bool:
    """Stage 4 pass bar, judged on the best checkpoint metrics."""
    return bool(
        ev["food"] > 0
        and ev["food"] > ko["food"]
        and ev["building_verified"] >= 0.5
        and (_ratio(ev["food"], no_place["food"]) >= 1.5 or _ratio(ev["alive_steps"], no_place["alive_steps"]) >= 1.5)
    )


def checkpoint_key(ev: dict, no_place: dict, ko: dict) -> tuple[bool, bool, float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (judge_pass(ev, no_place, ko), bool(ev["building_verified"] >= 0.5), float(ev["food"]))


def _baselines(args, evaluator, agents, eval_schedules):
    """Evaluate the random agent and scripted builder with and without placement."""
    name = evaluator.task.builder_name
    if args.smoke:
        return {
            f"{arm}_{metric}": 0.0
            for arm in ("random", name, name + "_no_place")
            for metric in ("food", "verified_frac")
        }
    results = {}

    def record(arm, out):
        results[f"{arm}_food"] = out["food"]
        results[f"{arm}_verified_frac"] = out["building_verified"]

    record(
        "random",
        evaluator.episode_worlds(RandomAgent(), jnp.zeros((args.eval_seeds, agents), jnp.float32), eval_schedules),
    )
    builder = evaluator.task.builder()
    params = batched_params(builder.default_params(), agents)
    genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.eval_seeds,) + x.shape), params)
    for suffix, allow_place in (("", True), ("_no_place", False)):
        record(name + suffix, evaluator.episode_worlds(builder, genomes, eval_schedules, allow_place=allow_place))
    return results


def setup(args: RunOptions, chem, task: BuildingTask):
    """Prepare training and held-out worlds for a solo building task."""
    init_genome, brain_cfg = load_init_genome(args.init_genome, matter_brain_config())
    brain = GrowingBrain(brain_cfg)
    evaluator = BuildingEvaluator(task, chem, args)
    groups, agents = args.pop // args.agents_per_world, args.agents_per_world
    eval_keys = jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds)
    eval_schedules = [(EVAL_SEED_BASE + i, i % 4, eval_keys[i]) for i in range(args.eval_seeds)]
    baselines = _baselines(args, evaluator, agents, eval_schedules)
    mutate = growing_mutator(brain_cfg)
    genomes = initial_population(
        brain, init_genome, args.pop, args.seed, mutate, args.mut_std, mix_fresh_frac=args.mix_fresh_frac
    )
    return SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        evaluator=evaluator,
        groups=groups,
        agents=agents,
        eval_schedules=eval_schedules,
        baselines=baselines,
        mutate=mutate,
        genomes=genomes,
        h_max=brain_cfg.hidden_max,
    )


def train_step(ctx, gen: int, genomes):
    """Run one Stage 4 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
    schedules = [((args.seed + gen * args.seeds + s) % SEED_MOD, s % 4, train_keys[s]) for s in range(args.seeds)]
    food, alive, flags = ctx.evaluator.episode_grouped(ctx.brain, grouped(genomes, ctx.groups, ctx.agents), schedules)
    food_per = food.mean(axis=0).reshape(-1)
    alive_per = alive.mean(axis=0).reshape(-1)
    fitness = food_per + args.survival_weight * alive_per
    flag_means = flags.mean(axis=(0, 1))
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "fitness_mean": float(fitness.mean()),
        "alive_frac": float((alive_per / args.steps).mean()),
    }
    for idx, (suffix, _key) in enumerate(ctx.evaluator.task.flags):
        row[f"train_{suffix}"] = float(flag_means[idx])
    return fitness, row


def evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome with placing allowed/denied/off."""
    worlds = single_grouped(best_single, ctx.agents, ctx.args.eval_seeds)
    no_place = ctx.evaluator.episode_worlds(ctx.brain, worlds, ctx.eval_schedules, allow_place=False)
    ko_worlds = single_grouped(learning_off(best_single), ctx.agents, ctx.args.eval_seeds)
    ev, ko = ctx.evaluator.episode_worlds_pair(ctx.brain, worlds, ko_worlds, ctx.eval_schedules)
    row_updates = arm_summary_fields("", ev, no_place, ko, ctx.evaluator.task.flags)
    meta = {
        "gen": gen,
        **{
            k: row_updates[k]
            for k in ("eval_food_plastic", "eval_building_verified_frac", "eval_food_no_place", "eval_food_knockout")
        },
        "seed": ctx.args.seed,
    }
    return CheckpointOutcome(
        row_updates=row_updates,
        key=checkpoint_key(ev, no_place, ko),
        payload=(ev, no_place, ko),
        checkpoint_meta=meta,
    )


def build_summary(ctx, result, started: float):
    """Return the Stage 4 summary dict and its final print line."""
    if result.last_payload is None:
        raise RuntimeError("no evaluation ran")
    final_ev, final_no_place, final_ko = result.last_payload
    best_ev, best_no_place, best_ko = result.best_payload if result.best_payload is not None else result.last_payload
    food_ratio = _ratio(best_ev["food"], best_no_place["food"])
    alive_ratio = _ratio(best_ev["alive_steps"], best_no_place["alive_steps"])
    stage4_pass = judge_pass(best_ev, best_no_place, best_ko)
    task = ctx.evaluator.task
    name = task.builder_name
    summary = {
        "stage4_pass": stage4_pass,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen) if result.best_gen is not None else None,
        **arm_summary_fields("final", final_ev, final_no_place, final_ko, task.flags),
        **arm_summary_fields("best", best_ev, best_no_place, best_ko, task.flags),
        "food_ratio_vs_no_place": food_ratio,
        "alive_ratio_vs_no_place": alive_ratio,
        **ctx.baselines,
        "seed": ctx.args.seed,
        "pop": ctx.args.pop,
        "agents_per_world": ctx.agents,
        "inventory_size": ctx.args.inventory_size,
        task.dimension: getattr(ctx.args, task.dimension),
        "bricks": ctx.args.bricks,
        "mix_fresh_frac": ctx.args.mix_fresh_frac,
        "gens": ctx.args.gens,
        "steps": ctx.args.steps,
        "survival_weight": ctx.args.survival_weight,
        "init_genome": str(ctx.args.init_genome) if ctx.args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    line = (
        f"stage4_pass={stage4_pass} best_food={best_ev['food']:.3f} best_no_place={best_no_place['food']:.3f} "
        f"best_ko={best_ko['food']:.3f} best_verified={best_ev['building_verified']:.3f} "
        f"final_food={final_ev['food']:.3f} food_ratio={food_ratio:.3f} "
        f"alive_ratio={alive_ratio:.3f} {name}={ctx.baselines[name + '_food']:.3f} "
        f"random={ctx.baselines['random_food']:.3f}"
    )
    return summary, line
