"""Evaluate Stage 2 forage-under-change runs with matched plastic and knockout conditions."""

from __future__ import annotations

import time

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import learning_off, make_brain
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.mutation_probe import record_probe
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    stage_context,
)
from evolutionary_neural_networks.scenarios.scripted import AdaptiveForager, FixedForager, RandomAgent
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    eval_keys,
    grouped,
    repeat_seeds,
    run_chunked,
    run_paired,
    single_grouped,
    train_keys,
    train_world_seeds,
    world_config,
)
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.tasks.stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    make_stage2_rollout,
    stage2_chems,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.tensors import as_numpy, tree_leaves, tree_map, tree_stack

EVAL_SEED_BASE, TRAIN_SEED_MOD = 20_000, 10_000
MAX_WORLDS = 256


def checkpoint_key(eval_post_plastic: float) -> tuple[float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (float(eval_post_plastic),)


def judge_pass(best_post: float, best_knockout_post: float, random_post: float) -> bool:
    """Stage 2 pass bar, judged on the best checkpoint metrics."""
    return bool(best_post > 0 and best_post >= 1.5 * best_knockout_post and best_post >= 3.0 * random_post)


class Stage2Evaluator:
    """Runs grouped or per-seed worlds through the Stage 2 rollout."""

    def __init__(self, chem_a, chem_b, world_cfg: WorldConfig, steps: int):
        self._chem_a, self._chem_b, self._cfg, self._steps = chem_a, chem_b, world_cfg, int(steps)
        self._rollouts: dict[int, object] = {}

    def _rollout(self, brain):
        if id(brain) not in self._rollouts:
            self._rollouts[id(brain)] = make_stage2_rollout(self._chem_a, self._chem_b, brain, self._cfg, self._steps)
        return self._rollouts[id(brain)]

    def _seed_worlds(self, schedules, brain, groups: int):
        """Build the initial states and schedules in seed-major order."""
        cells_list, spawns, keys = [], [], []
        for seed, key, _p, _s in schedules:
            cells, spawn = build_stage2_cells(self._cfg.grid, self._chem_a, int(seed), int(self._cfg.max_agents))
            cells_list.append(cells)
            spawns.append(spawn)
            keys.append(key)
        cells_batch = tree_stack(cells_list)
        spawn_batch = torch.as_tensor(np.stack(spawns))
        states = build_batched_states(
            self._cfg, self._chem_a, brain, cells_batch, spawn_batch, torch.stack(keys), groups
        )
        pol = torch.tensor([s[2] for s in schedules], dtype=torch.int32).repeat_interleave(groups)
        shifts = torch.tensor([s[3] for s in schedules], dtype=torch.int32).repeat_interleave(groups)
        return states, pol, shifts

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(tree_leaves(grouped_genomes)[0].shape[0])
        seeds = len(schedules)
        states, pol, shifts = self._seed_worlds(schedules, brain, groups)
        inputs = (states, repeat_seeds(grouped_genomes, seeds), pol, shifts)
        shape = (seeds, groups, int(self._cfg.max_agents))
        return tuple(out.reshape(shape) for out in run_chunked(self._rollout(brain), inputs, MAX_WORLDS))

    @staticmethod
    def _means(out) -> tuple[float, ...]:
        return tuple(float(as_numpy(x).mean()) for x in out)

    def episode_worlds(self, brain, world_genomes, schedules):
        states, pol, shifts = self._seed_worlds(schedules, brain, 1)
        return self._means(self._rollout(brain)(states, world_genomes, pol, shifts))

    def episode_worlds_pair(self, brain, genomes_a, genomes_b, schedules):
        """Evaluate plastic and knockout genomes in one batched launch."""
        states, *extras = self._seed_worlds(schedules, brain, 1)
        out_a, out_b = run_paired(self._rollout(brain), states, genomes_a, genomes_b, extras)
        return self._means(out_a), self._means(out_b)


def _baselines(evaluator: Stage2Evaluator, agents: int, eval_seeds: int, eval_schedules):
    """Return `(random_pre, random_post, baselines)` on the eval schedules."""
    random_pre, random_post, _ra = evaluator.episode_worlds(
        RandomAgent(), torch.zeros((eval_seeds, agents)), eval_schedules
    )
    baselines = {}
    for name, agent in (("fixed", FixedForager()), ("adaptive", AdaptiveForager())):
        params = batched_params(agent.default_params(), agents)
        genomes = tree_map(lambda x: x.expand(eval_seeds, *x.shape), params)
        pre, post, _alive = evaluator.episode_worlds(agent, genomes, eval_schedules)
        baselines[f"{name}_pre_food"] = pre
        baselines[f"{name}_post_food"] = post
    return random_pre, random_post, baselines


def setup(args: RunOptions, chem):
    """Build Stage 2 brain/evaluator/baselines and the starting population."""
    chem_a, chem_b = stage2_chems(chem)
    init_genome, brain_cfg = stage_start(args, matter_brain_config())
    brain = make_brain(brain_cfg)
    world_cfg = world_config(args)
    evaluator = Stage2Evaluator(chem_a, chem_b, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    agents = args.agents_per_world
    keys = eval_keys(args.seed, args.eval_seeds)
    eval_schedules = []
    for i in range(args.eval_seeds):
        eval_seed = EVAL_SEED_BASE + i
        polarity, shift = draw_shift_schedule(eval_seed, args.steps, polarity=i % 2)
        eval_schedules.append((eval_seed, keys[i], polarity, shift))  # balanced polarity by index
    random_pre, random_post, baselines = _baselines(evaluator, agents, args.eval_seeds, eval_schedules)
    return stage_context(
        args,
        brain,
        brain_cfg,
        init_genome,
        probe=record_probe(chem, world_cfg.body) if args.mutation_effect else None,
        evaluator=evaluator,
        groups=groups,
        agents=agents,
        eval_schedules=eval_schedules,
        random_pre=random_pre,
        random_post=random_post,
        baselines=baselines,
    )


def train_step(ctx, gen: int, genomes):
    """Run one Stage 2 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    keys = train_keys(args.seed, gen, args.seeds)
    schedules = []
    for s, seed_val in enumerate(train_world_seeds(args.seed, gen, args.seeds, TRAIN_SEED_MOD)):
        _pol, shift = draw_shift_schedule(seed_val, args.steps, polarity=s % 2)
        schedules.append((seed_val, keys[s], s % 2, shift))
    pre, post, alive = ctx.evaluator.episode_grouped(ctx.brain, grouped(genomes, ctx.groups, ctx.agents), schedules)
    pre_per = pre.mean(axis=0, dtype=np.float64).reshape(-1)
    post_per = post.mean(axis=0, dtype=np.float64).reshape(-1)
    alive_per = alive.mean(axis=0, dtype=np.float64).reshape(-1)
    fitness = post_per + args.pre_weight * pre_per + args.survival_weight * alive_per
    fitness = (fitness - layer_cost(args, genomes)).astype(np.float32)
    row = {
        "pre_food_mean": float(pre_per.mean()),
        "post_food_mean": float(post_per.mean()),
        "post_food_best": float(post_per.max()),
        "fitness_mean": float(fitness.mean()),
        "fitness_best": float(fitness.max()),
        "alive_frac": float((alive_per / args.steps).mean()),
    }
    return fitness, row


def evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome plastic vs knockout on eval seeds."""
    args = ctx.args
    worlds = single_grouped(best_single, ctx.agents, args.eval_seeds)
    ko_worlds = single_grouped(learning_off(best_single), ctx.agents, args.eval_seeds)
    (eval_pre, eval_post, _a), (ko_pre, ko_post, _b) = ctx.evaluator.episode_worlds_pair(
        ctx.brain, worlds, ko_worlds, ctx.eval_schedules
    )
    meta = {
        "gen": gen,
        "eval_post_plastic": eval_post,
        "eval_post_knockout": ko_post,
        "random_post_food": ctx.random_post,
        "fixed_post_food": ctx.baselines["fixed_post_food"],
        "adaptive_post_food": ctx.baselines["adaptive_post_food"],
        "seed": args.seed,
        "init_genome": str(args.init_genome) if args.init_genome else None,
    }
    return CheckpointOutcome(
        row_updates={
            "eval_post_plastic": eval_post,
            "eval_pre_plastic": eval_pre,
            "eval_post_knockout": ko_post,
            "eval_pre_knockout": ko_pre,
        },
        key=checkpoint_key(eval_post),
        payload=(eval_pre, eval_post, ko_pre, ko_post),
        checkpoint_meta=meta,
    )


def build_summary(ctx, result, started: float):
    """Return the Stage 2 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    best_eval_pre, best_eval_post, best_eval_pre_knockout, best_eval_knockout = result.best_payload
    final_pre, final_post, final_ko_pre, final_ko = result.last_payload
    stage2_pass = judge_pass(best_eval_post, best_eval_knockout, ctx.random_post)
    ratio_ko = (
        best_eval_post / best_eval_knockout if best_eval_knockout > 0 else ("inf" if best_eval_post > 0 else None)
    )
    ratio_rand = best_eval_post / ctx.random_post if ctx.random_post > 0 else ("inf" if best_eval_post > 0 else None)
    summary = {
        "stage2_pass": stage2_pass,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen),
        "final_eval_post_plastic": final_post,
        "final_eval_post_knockout": final_ko,
        "final_eval_pre_plastic": final_pre,
        "final_eval_pre_knockout": final_ko_pre,
        "best_eval_post_plastic": best_eval_post,
        "best_eval_post_knockout": best_eval_knockout,
        "best_eval_pre_plastic": best_eval_pre,
        "best_eval_pre_knockout": best_eval_pre_knockout,
        "ratio_vs_knockout": ratio_ko,
        "ratio_vs_random": ratio_rand,
        "random_pre_food": ctx.random_pre,
        "random_post_food": ctx.random_post,
        "fixed_pre_food": ctx.baselines["fixed_pre_food"],
        "fixed_post_food": ctx.baselines["fixed_post_food"],
        "adaptive_pre_food": ctx.baselines["adaptive_pre_food"],
        "adaptive_post_food": ctx.baselines["adaptive_post_food"],
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": ctx.agents,
        "gens": args.gens,
        "steps": args.steps,
        "pre_weight": args.pre_weight,
        "survival_weight": args.survival_weight,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    line = (
        f"stage2_pass={stage2_pass} best_post={best_eval_post:.3f} best_ko={best_eval_knockout:.3f} "
        f"final_post={final_post:.3f} final_ko={final_ko:.3f} "
        f"random_post={ctx.random_post:.3f} fixed_post={ctx.baselines['fixed_post_food']:.3f} "
        f"adaptive_post={ctx.baselines['adaptive_post_food']:.3f}"
    )
    return summary, line
