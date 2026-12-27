"""Evaluate Stage 3 tool/terrain-use runs with matched plastic and knockout conditions."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import learning_off, make_brain
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    stage_context,
)
from evolutionary_neural_networks.scenarios.scripted import ChainAgent, RandomAgent, ReactiveForager, WaitNearWater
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
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells, make_stage3_rollout
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.tensors import as_numpy, tree_leaves, tree_map, tree_stack

EVAL_SEED_BASE, TRAIN_SEED_MOD = 30_000, 10_000
FLAG_NAMES = ("berm_dug", "water_in_terrace", "irrigated_growth", "seed_placed", "plant_sprouted", "chain_verified")
MAX_WORLDS = 256  # rollout launch chunk cap; per-world results are chunk-invariant


class Stage3Evaluator:
    """Runs grouped or per-seed rotated worlds through the Stage 3 rollout."""

    def __init__(self, chem, world_cfg: WorldConfig, steps: int):
        self._chem = chem
        self._cfg = world_cfg
        self._steps = int(steps)
        # Every hardness is 0 or more, so this body breaks no block (ADR 0034).
        self._no_dig_cfg = replace(world_cfg, body=replace(world_cfg.body, dig_strength=-1.0))
        self._rollouts: dict[tuple[int, bool], object] = {}

    def _rollout(self, brain, allow_dig: bool = True):
        key = (id(brain), allow_dig)
        if key not in self._rollouts:
            cfg = self._cfg if allow_dig else self._no_dig_cfg
            self._rollouts[key] = make_stage3_rollout(self._chem, brain, cfg, self._steps)
        return self._rollouts[key]

    def _seed_worlds(self, schedules, brain, groups: int):
        """Build each seed once and replicate its starting world across groups."""
        cells_list, spawns, berms, terraces, keys = [], [], [], [], []
        for seed, side, key in schedules:
            cells, spawn, meta = build_stage3_cells(self._cfg.grid, self._chem, int(seed), int(side))
            cells_list.append(cells)
            spawns.append(spawn)
            berms.append(np.asarray(meta["berm_mask"]))
            terraces.append(np.asarray(meta["terrace_mask"]))
            keys.append(key)
        cells_batch = tree_stack(cells_list)
        spawn_batch = torch.as_tensor(np.stack(spawns), dtype=torch.int32)
        states = build_batched_states(self._cfg, self._chem, brain, cells_batch, spawn_batch, torch.stack(keys), groups)
        return states, torch.as_tensor(np.stack(berms)), torch.as_tensor(np.stack(terraces))

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(tree_leaves(grouped_genomes)[0].shape[0])
        seeds = len(schedules)
        states, berm, terrace = self._seed_worlds(schedules, brain, groups)
        masks = (berm.repeat_interleave(groups, dim=0), terrace.repeat_interleave(groups, dim=0))
        inputs = (states, repeat_seeds(grouped_genomes, seeds), *masks)
        food, alive, *flags = run_chunked(self._rollout(brain), inputs, MAX_WORLDS)
        agents = int(self._cfg.max_agents)
        return (
            food.reshape(seeds, groups, agents),
            alive.reshape(seeds, groups, agents),
            np.stack(flags, axis=-1).reshape(seeds, groups, -1),
        )

    @staticmethod
    def _summarize(out) -> dict:
        result = {"food": float(as_numpy(out[0]).mean()), "alive_steps": float(as_numpy(out[1]).mean())}
        for name, flags in zip(FLAG_NAMES, out[2:], strict=True):
            result[name] = float(as_numpy(flags, dtype=np.float32).mean())
        return result

    def episode_worlds(self, brain, world_genomes, schedules, allow_dig: bool = True) -> dict:
        states, berm, terrace = self._seed_worlds(schedules, brain, 1)
        return self._summarize(self._rollout(brain, allow_dig)(states, world_genomes, berm, terrace))

    def episode_worlds_pair(self, brain, genomes_a, genomes_b, schedules) -> tuple[dict, dict]:
        """Evaluate two genome sets on the same seeds in one batched launch."""
        states, *masks = self._seed_worlds(schedules, brain, 1)
        out_a, out_b = run_paired(self._rollout(brain), states, genomes_a, genomes_b, masks)
        return self._summarize(out_a), self._summarize(out_b)


def _meets_other_conditions(ev: dict, ko: dict, baselines: dict) -> bool:
    """Every condition of the Stage 3 pass bar except the no-dig control."""
    return bool(
        ev["food"] > 0
        and ev["food"] >= 1.3 * baselines["reactive_food"]
        and ev["food"] >= 1.3 * baselines["wait_food"]
        and ev["food"] > ko["food"]
        and ev["chain_verified"] >= 0.5
    )


def judge_pass(ev: dict, ko: dict, no_dig_food: float | None, baselines: dict) -> bool:
    """Stage 3 pass bar (ADR 0034), judged on the best checkpoint metrics.

    `no_dig_food` is None when the no-dig control did not run, which never passes.
    """
    return _meets_other_conditions(ev, ko, baselines) and no_dig_food is not None and ev["food"] > no_dig_food


def checkpoint_key(ev: dict, ko: dict, no_dig_food: float | None, baselines: dict) -> tuple[bool, float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (judge_pass(ev, ko, no_dig_food, baselines), float(ev["food"]))


def _baselines(args: RunOptions, evaluator: Stage3Evaluator, agents: int, eval_schedules) -> dict:
    """Return scripted-baseline foods/chains; all zero under `--smoke`."""
    baselines = {}
    if args.smoke:
        for name in ("random", "reactive", "wait", "chain_agent"):
            baselines[f"{name}_food"] = 0.0
            baselines[f"{name}_chain_frac"] = 0.0
        return baselines
    random_out = evaluator.episode_worlds(
        RandomAgent(), torch.zeros((args.eval_seeds, agents), dtype=torch.float32), eval_schedules
    )
    baselines.update(random_food=random_out["food"], random_chain_frac=random_out["chain_verified"])
    for name, agent in (("reactive", ReactiveForager()), ("wait", WaitNearWater()), ("chain_agent", ChainAgent())):
        params = batched_params(agent.default_params(), agents)
        genomes = tree_map(lambda x: torch.broadcast_to(x, (args.eval_seeds,) + x.shape), params)
        out = evaluator.episode_worlds(agent, genomes, eval_schedules)
        baselines.update({f"{name}_food": out["food"], f"{name}_chain_frac": out["chain_verified"]})
    return baselines


def setup(args: RunOptions, chem):
    """Build Stage 3 brain/evaluator/baselines and the starting population."""
    init_genome, brain_cfg = stage_start(args, matter_brain_config())
    brain = make_brain(brain_cfg)
    world_cfg = world_config(args)
    evaluator = Stage3Evaluator(chem, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    agents = args.agents_per_world
    keys = eval_keys(args.seed, args.eval_seeds)
    eval_schedules = [(EVAL_SEED_BASE + i, i % 4, keys[i]) for i in range(args.eval_seeds)]
    baselines = _baselines(args, evaluator, agents, eval_schedules)
    return stage_context(
        args,
        brain,
        brain_cfg,
        init_genome,
        evaluator=evaluator,
        groups=groups,
        agents=agents,
        eval_schedules=eval_schedules,
        baselines=baselines,
    )


def train_step(ctx, gen: int, genomes):
    """Run one Stage 3 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    keys = train_keys(args.seed, gen, args.seeds)
    seeds = train_world_seeds(args.seed, gen, args.seeds, TRAIN_SEED_MOD)
    schedules = [(seed_val, s % 4, keys[s]) for s, seed_val in enumerate(seeds)]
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
        "train_berm_dug_frac": float(flag_means[0]),
        "train_water_frac": float(flag_means[1]),
        "train_chain_frac": float(flag_means[5]),
    }
    return fitness, row


def evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome plastic vs knockout on eval seeds.

    The no-dig control runs only when it decides the pass result.
    """
    args = ctx.args
    worlds = single_grouped(best_single, ctx.agents, args.eval_seeds)
    ko_worlds = single_grouped(learning_off(best_single), ctx.agents, args.eval_seeds)
    ev, ko = ctx.evaluator.episode_worlds_pair(ctx.brain, worlds, ko_worlds, ctx.eval_schedules)
    no_dig_food = None
    if _meets_other_conditions(ev, ko, ctx.baselines):
        no_dig_food = ctx.evaluator.episode_worlds(ctx.brain, worlds, ctx.eval_schedules, allow_dig=False)["food"]
    meta = {
        "gen": gen,
        "eval_food_plastic": ev["food"],
        "eval_chain_frac": ev["chain_verified"],
        "eval_food_knockout": ko["food"],
        "eval_food_no_dig": no_dig_food,
        "seed": args.seed,
    }
    return CheckpointOutcome(
        row_updates={
            "eval_food_plastic": ev["food"],
            "eval_chain_frac": ev["chain_verified"],
            "eval_berm_dug_frac": ev["berm_dug"],
            "eval_water_frac": ev["water_in_terrace"],
            "eval_growth_frac": ev["irrigated_growth"],
            "eval_food_knockout": ko["food"],
            "eval_knockout_chain_frac": ko["chain_verified"],
            "eval_food_no_dig": no_dig_food,
        },
        key=checkpoint_key(ev, ko, no_dig_food, ctx.baselines),
        payload=(ev, ko, no_dig_food),
        checkpoint_meta=meta,
    )


def build_summary(ctx, result, started: float):
    """Return the Stage 3 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:
        raise RuntimeError("no evaluation ran")
    final_ev, final_ko, final_no_dig = result.last_payload
    best_ev, best_ko, best_no_dig = result.best_payload
    reactive_food = ctx.baselines["reactive_food"]
    wait_food = ctx.baselines["wait_food"]
    stage3_pass = judge_pass(best_ev, best_ko, best_no_dig, ctx.baselines)
    summary = {
        "stage3_pass": stage3_pass,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen),
        "final_eval_food_plastic": final_ev["food"],
        "final_eval_food_knockout": final_ko["food"],
        "final_eval_food_no_dig": final_no_dig,
        "final_eval_chain_frac": final_ev["chain_verified"],
        "final_eval_knockout_chain_frac": final_ko["chain_verified"],
        "final_berm_dug_frac": final_ev["berm_dug"],
        "final_water_frac": final_ev["water_in_terrace"],
        "final_growth_frac": final_ev["irrigated_growth"],
        "final_seed_placed_frac": final_ev["seed_placed"],
        "final_sprouted_frac": final_ev["plant_sprouted"],
        "best_eval_food_plastic": best_ev["food"],
        "best_eval_chain_frac": best_ev["chain_verified"],
        "best_eval_food_knockout": best_ko["food"],
        "best_eval_food_no_dig": best_no_dig,
        "best_eval_knockout_chain_frac": best_ko["chain_verified"],
        "best_berm_dug_frac": best_ev["berm_dug"],
        "best_water_frac": best_ev["water_in_terrace"],
        "best_growth_frac": best_ev["irrigated_growth"],
        "best_seed_placed_frac": best_ev["seed_placed"],
        "best_sprouted_frac": best_ev["plant_sprouted"],
        "ratio_vs_reactive": best_ev["food"] / reactive_food if reactive_food > 0 else None,
        "ratio_vs_wait": best_ev["food"] / wait_food if wait_food > 0 else None,
        **ctx.baselines,
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": ctx.agents,
        "gens": args.gens,
        "steps": args.steps,
        "survival_weight": args.survival_weight,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    line = (
        f"stage3_pass={stage3_pass} best_food={best_ev['food']:.3f} best_ko={best_ko['food']:.3f} "
        f"best_no_dig={'not run' if best_no_dig is None else f'{best_no_dig:.3f}'} "
        f"final_food={final_ev['food']:.3f} final_ko={final_ko['food']:.3f} "
        f"chain={best_ev['chain_verified']:.3f} reactive={reactive_food:.3f} wait={wait_food:.3f} "
        f"random={ctx.baselines['random_food']:.3f} chain_agent={ctx.baselines['chain_agent_food']:.3f}"
    )
    return summary, line
