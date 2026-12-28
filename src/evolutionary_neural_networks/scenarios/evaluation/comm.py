"""Evaluate Stage C1 communication runs across active, muted, deaf, knockout, and flip arms."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.io import BrainConfig, matter_brain_config
from evolutionary_neural_networks.brains.registry import learning_off, make_brain
from evolutionary_neural_networks.scenarios import stage_common as sc
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.population import with_brain_options
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    checkpoint_brain,
    stage_context,
)
from evolutionary_neural_networks.scenarios.scripted import RandomAgent
from evolutionary_neural_networks.scenarios.scripted.comm import ScriptedScout
from evolutionary_neural_networks.scenarios.tasks import comm
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import as_numpy, tree_stack

MAX_WORLDS = 256


def _maybe_upgrade(genome: dict, loaded_cfg: BrainConfig, key):
    """Widen a loaded genome to scalar 20 / actions 14, and keep every other saved brain setting."""
    new_cfg = replace(loaded_cfg, scalar_inputs=20, n_outputs=14)
    if new_cfg == loaded_cfg:
        return genome, loaded_cfg
    upgraded = upgrade_genome_io(genome, loaded_cfg, new_cfg, key)
    # Older checkpoints can omit genes whose defaults differ from a zero-filled template.
    return {name: leaf for name, leaf in upgraded.items() if name in genome}, new_cfg


class CommEvaluator:
    """Comm rollouts over seed schedules with cached configs and causal arm flag overrides."""

    def __init__(self, chem, grid: Config, steps: int, trials: int, physics_ticks: int, *, fluid_flow=False):
        self._chem = comm.comm_chem(chem)
        self._grid, self._steps = grid, int(steps)
        self._trials, self._physics = int(trials), int(physics_ticks)
        self._rollouts: dict = {}
        self._configs = {
            (allow_signal, allow_hear): WorldConfig(
                grid=self._grid,
                body=BodyConfig(signal_channels=2, allow_signal=allow_signal, allow_hear=allow_hear),
                max_agents=2,
                physics_ticks=self._physics,
                fluid_flow=fluid_flow,
            )
            for allow_signal in (True, False)
            for allow_hear in (True, False)
        }

    def _cfg(self, allow_signal: bool = True, allow_hear: bool = True) -> WorldConfig:
        return self._configs[(bool(allow_signal), bool(allow_hear))]

    def _rollout(self, scout, listener, allow_signal: bool, allow_hear: bool):
        key = (id(scout), id(listener), allow_signal, allow_hear)
        if key not in self._rollouts:
            self._rollouts[key] = comm.make_comm_rollout(
                self._chem,
                scout,
                listener,
                self._cfg(allow_signal, allow_hear),
                steps_per_trial=self._steps,
                trials=self._trials,
            )
        return self._rollouts[key]

    def episode(
        self, scheds, groups, b_state, l_brain, l_gen, s_brain, s_gen, allow_signal=True, allow_hear=True
    ) -> dict:
        """Evaluate flat per-world genomes; return means plus per-world arrays.

        Each schedule key draws the food sides of its world, so every genome of one world gets the same sides."""
        built = [comm.build_comm_cells(self._grid, self._chem, int(s[0]), int(s[1]), int(s[2])) for s in scheds]
        cells_batch = tree_stack([b[0] for b in built])
        spawn_batch = torch.as_tensor(np.stack([b[1] for b in built]), dtype=torch.int32)
        keys = torch.stack([s[3] for s in scheds])
        states = sc.build_batched_states(
            self._cfg(allow_signal, allow_hear), self._chem, b_state, cells_batch, spawn_batch, keys, groups
        )
        facing = np.repeat(np.stack([b[2]["init_facing"] for b in built]), groups, axis=0)
        states = states.replace(bodies=states.bodies.replace(facing=torch.as_tensor(facing, dtype=torch.int32)))

        def rep(arrays):
            return torch.as_tensor(np.repeat(np.stack(arrays), groups, axis=0))

        west, east = rep([b[2]["west_mask"] for b in built]), rep([b[2]["east_mask"] for b in built])
        food0 = torch.as_tensor(np.repeat([int(s[2]) for s in scheds], groups), dtype=torch.int32)
        out = self._rollout(s_brain, l_brain, allow_signal, allow_hear)(
            states, s_gen, l_gen, west, east, food0, keys.repeat_interleave(groups, dim=0)
        )
        food = as_numpy(out[0], dtype=np.float32)
        alive = as_numpy(out[1], dtype=np.float32)
        tcorr = as_numpy(out[5])
        res = {"group_food": food, "alive": alive, "trial_correct": tcorr}
        res.update(
            food=float(food.mean()),
            alive_steps=float(alive.sum(axis=1).mean()),
            choice_accuracy=float(tcorr.astype(np.float64).mean()),
            signal_mi_bits=comm.signal_mutual_info_bits(as_numpy(out[2]), as_numpy(out[7])),
        )
        return res


def judge_pass(active: dict, muted: dict, deaf: dict, ko: dict) -> bool:
    """Stage C1 pass bar (ADR 0013) on one arm set."""
    return bool(
        active["food"] > 0
        and sc.causal_ratio(active["food"], muted["food"]) >= 1.5
        and sc.causal_ratio(active["food"], deaf["food"]) >= 1.5
        and active["food"] > ko["food"]
        and active["signal_mi_bits"] >= 0.30
        and active["choice_accuracy"] >= 0.75
    )


def checkpoint_key(active: dict, muted: dict, deaf: dict, ko: dict) -> tuple:
    """Selection key for the saved best checkpoint; higher wins, ties keep earlier."""
    return (judge_pass(active, muted, deaf, ko), bool(active["signal_mi_bits"] >= 0.30), float(active["food"]))


def _schedules(base: int, count: int, key_seed: int):
    """Return balanced `(seed, side, food_side, key)` schedules from a seed base."""
    keys = list(rng.split(rng.key(key_seed), count))
    return [(base + i, (i // 2) % 4, i % 2, keys[i]) for i in range(count)]


def setup(args: RunOptions, chem):
    """Build Stage C1 brain/evaluator/schedules and the starting population."""
    brain_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14)
    init_genome = None
    if args.population is not None:
        brain_cfg = args.population.config
    elif args.init_genome is not None:
        loaded, loaded_cfg, _meta = load_genome(args.init_genome, defaults=matter_brain_config())
        init_genome, brain_cfg = _maybe_upgrade(loaded, loaded_cfg, rng.key(args.seed + 31337))
    init_genome, brain_cfg = with_brain_options(args, init_genome, brain_cfg)
    brain = make_brain(brain_cfg)
    grid = Config(args.grid[0], args.grid[1], args.grid[2])
    evaluator = CommEvaluator(chem, grid, args.steps, args.trials, args.physics_ticks, fluid_flow=args.fluid_flow)
    scripted = ScriptedScout() if args.mode == "listener" else None

    def bind_brain(ctx):
        ctx.scout_brain = scripted if scripted is not None else ctx.brain

    val_schedules = _schedules(comm.VAL_SEED_BASE, args.val_seeds, args.seed + 999_983)
    eval_schedules = _schedules(comm.EVAL_SEED_BASE, args.eval_seeds, args.seed + 888_887)
    return stage_context(
        args,
        brain,
        brain_cfg,
        init_genome,
        args.mix_fresh_frac,
        evaluator=evaluator,
        bind_brain=bind_brain,
        val_schedules=val_schedules,
        eval_schedules=eval_schedules,
    )


def _eval_single(ctx, genome, schedules, with_random: bool = False, flip: bool = False) -> dict:
    args = ctx.args
    w = len(schedules)
    scout = ScriptedScout(flip=True) if flip else ctx.scout_brain
    s_gen = tile_genome(scout.default_params(), w) if args.mode == "listener" or flip else tile_genome(genome, w)
    l_gen = tile_genome(genome, w)
    ko_gen = tile_genome(learning_off(genome), w)
    arms = {}
    for name, lg, s_flag, h_flag in (
        ("active", l_gen, True, True),
        ("muted", l_gen, False, True),
        ("deaf", l_gen, True, False),
        ("knockout", ko_gen, True, True),
    ):
        arms[name] = ctx.evaluator.episode(schedules, 1, ctx.brain, ctx.brain, lg, scout, s_gen, s_flag, h_flag)
    if with_random:
        rand = RandomAgent()
        arms["random"] = ctx.evaluator.episode(schedules, 1, rand, rand, {}, scout, s_gen, True, True)
    return arms


def train_step(ctx, gen: int, genomes):
    """Run one Stage C1 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    keys = sc.train_keys(args.seed, gen, args.seeds)
    seeds = sc.train_world_seeds(args.seed, gen, args.seeds, comm.TRAIN_SEED_MOD)
    schedules = [(seed_val, s % 4, (s + gen) % 2, keys[s]) for s, seed_val in enumerate(seeds)]
    l_flat = sc.repeat_seeds(genomes, args.seeds)
    s_flat = tile_genome(ctx.scout_brain.default_params(), args.seeds * args.pop) if args.mode == "listener" else l_flat
    train_out = ctx.evaluator.episode(
        schedules, args.pop, ctx.brain, ctx.brain, l_flat, ctx.scout_brain, s_flat, True, True
    )
    food_per = train_out["group_food"].reshape(args.seeds, args.pop).mean(axis=0, dtype=np.float64)
    alive_per = (
        train_out["alive"].sum(axis=1, dtype=np.float64).reshape(args.seeds, args.pop).mean(axis=0, dtype=np.float64)
    )
    # Few new genomes reach the fruit, so a correct first entry also counts. Without the signal it is a coin toss.
    correct_per = (
        train_out["trial_correct"]
        .sum(axis=1, dtype=np.float64)
        .reshape(args.seeds, args.pop)
        .mean(axis=0, dtype=np.float64)
    )
    fitness = food_per + args.choice_weight * correct_per + args.survival_weight * alive_per
    fitness = (fitness - layer_cost(args, genomes)).astype(np.float32)
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "train_correct_frac": float(train_out["trial_correct"].mean()),
        "fitness_mean": float(fitness.mean()),
    }
    return fitness, row


def evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome on validation arms."""
    args = ctx.args
    arms = _eval_single(ctx, best_single, ctx.val_schedules)
    act, mut, deaf, ko = arms["active"], arms["muted"], arms["deaf"], arms["knockout"]
    meta = {"gen": gen, "val_food_active": act["food"], "seed": args.seed, "mode": args.mode}
    return CheckpointOutcome(
        row_updates={
            "val_food_active": act["food"],
            "val_food_muted": mut["food"],
            "val_food_deaf": deaf["food"],
            "val_food_knockout": ko["food"],
            "val_choice_accuracy": act["choice_accuracy"],
            "val_signal_mi_bits": act["signal_mi_bits"],
        },
        key=checkpoint_key(act, mut, deaf, ko),
        payload=arms,
        checkpoint_meta=meta,
    )


def _arm_fields(prefix: str, arms: dict) -> dict:
    """Return one arm set's summary fields under `prefix_`."""
    fields = {f"{prefix}_food_{n}": arms[n]["food"] for n in arms}
    fields.update({f"{prefix}_alive_{n}": arms[n]["alive_steps"] for n in arms})
    fields[f"{prefix}_choice_accuracy_active"] = arms["active"]["choice_accuracy"]
    fields[f"{prefix}_signal_mi_bits"] = arms["active"]["signal_mi_bits"]
    return fields


def build_summary(ctx, result, started: float):
    """Return the Stage C1 summary dict and its final print line. All final arms score the saved best genome."""
    args = ctx.args
    if result.best_single is None or result.best_payload is None:
        raise RuntimeError("no evaluation ran")
    best_val = result.best_payload
    with checkpoint_brain(ctx, result):
        final_arms = _eval_single(ctx, result.best_single, ctx.eval_schedules, with_random=True)
        flip_fields: dict = {}
        if args.mode == "listener":
            for label, genome_f in (
                ("plastic", result.best_single),
                ("knockout", learning_off(result.best_single)),
            ):
                acc = _eval_single(ctx, genome_f, ctx.eval_schedules, flip=True)["active"]["trial_correct"].mean(axis=0)
                flip_fields[f"flip_trial_accuracy_{label}"] = [float(v) for v in acc]
    fa = final_arms["active"]
    summary = {
        "mode": args.mode,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen),
        "seed": args.seed,
        "pop": args.pop,
        "gens": args.gens,
        "steps_per_trial": args.steps,
        "trials": args.trials,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    summary.update(
        comm_pass=judge_pass(fa, final_arms["muted"], final_arms["deaf"], final_arms["knockout"]),
        val_pass=judge_pass(best_val["active"], best_val["muted"], best_val["deaf"], best_val["knockout"]),
    )
    summary.update({**_arm_fields("best_eval", best_val), **_arm_fields("final_eval", final_arms), **flip_fields})
    line = (
        f"comm_pass={summary['comm_pass']} best_gen={result.best_gen} food={fa['food']:.2f} "
        f"choice={fa['choice_accuracy']:.2f} mi={fa['signal_mi_bits']:.2f}"
    )
    return summary, line
