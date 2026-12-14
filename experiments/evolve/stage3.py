"""Stage 3 tool/terrain-use evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on solo rotated depth-task worlds. Fitness is food plus a tiny survival
tie-breaker over balanced-orientation train seeds; no material-named shaping. Held-out eval verifies the causal
chain (dug berm, flooded terrace, irrigated growth) on every seed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import ChainAgent, RandomAgent, ReactiveForager, WaitNearWater
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states, grouped
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    add_common_stage_args,
    initial_population,
    load_init_genome,
    resolve_out_dir,
    run_stage_loop,
    write_summary,
)
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells, make_stage3_rollout

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EVAL_SEED_BASE, TRAIN_SEED_MOD = 30_000, 10_000
FLAG_NAMES = ("berm_dug", "water_in_terrace", "irrigated_growth", "seed_placed", "plant_sprouted", "chain_verified")
MAX_WORLDS = 256  # rollout launch chunk cap; per-world results are chunk-invariant


class _Evaluator:
    def __init__(self, chem, world_cfg: WorldConfig, steps: int):
        self._chem = chem
        self._cfg = world_cfg
        self._steps = int(steps)
        self._rollouts: dict[int, object] = {}

    def _rollout(self, brain):
        if id(brain) not in self._rollouts:
            self._rollouts[id(brain)] = make_stage3_rollout(self._chem, brain, self._cfg, self._steps)
        return self._rollouts[id(brain)]

    def _seed_worlds(self, schedules, brain, groups: int):
        """Build stacked states for all seeds under one traced-spawn jit."""
        cells_list, spawns, berms, terraces, keys = [], [], [], [], []
        for seed, side, key in schedules:
            cells, spawn, meta = build_stage3_cells(self._cfg.grid, self._chem, int(seed), int(side))
            cells_list.append(cells)
            spawns.append(spawn)
            berms.append(np.asarray(meta["berm_mask"]))
            terraces.append(np.asarray(meta["terrace_mask"]))
            keys.append(key)
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells_list)
        spawn_batch = jnp.asarray(np.concatenate(spawns, axis=0), jnp.int32).reshape(len(schedules), -1, 3)
        states = build_batched_states(self._cfg, self._chem, brain, cells_batch, spawn_batch, jnp.stack(keys), groups)
        return states, jnp.stack(berms), jnp.stack(terraces)

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        seeds = len(schedules)
        states, berm, terrace = self._seed_worlds(schedules, brain, groups)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped_genomes)
        genomes = jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), genomes)
        berm_r = jnp.broadcast_to(berm[:, None], (seeds, groups) + berm.shape[1:]).reshape(
            (seeds * groups,) + berm.shape[1:]
        )
        terr_r = jnp.broadcast_to(terrace[:, None], (seeds, groups) + terrace.shape[1:]).reshape(
            (seeds * groups,) + terrace.shape[1:]
        )
        rollout = self._rollout(brain)
        foods, alives, flag_rows = [], [], []
        for start in range(0, seeds * groups, MAX_WORLDS):
            stop = min(start + MAX_WORLDS, seeds * groups)

            def sub(x, start=start, stop=stop):
                return x[start:stop]

            out = rollout(jax.tree.map(sub, states), jax.tree.map(sub, genomes), berm_r[start:stop], terr_r[start:stop])
            foods.append(np.asarray(out[0], dtype=np.float32))
            alives.append(np.asarray(out[1], dtype=np.float32))
            flag_rows.append(np.stack([np.asarray(f, dtype=np.float32) for f in out[2:]], axis=-1))
        agents = int(self._cfg.max_agents)
        return (
            np.concatenate(foods).reshape(seeds, groups, agents),
            np.concatenate(alives).reshape(seeds, groups, agents),
            np.concatenate(flag_rows).reshape(seeds, groups, -1),
        )

    @staticmethod
    def _summarize(out) -> dict:
        result = {"food": float(np.asarray(out[0]).mean()), "alive_steps": float(np.asarray(out[1]).mean())}
        for name, flags in zip(FLAG_NAMES, out[2:], strict=True):
            result[name] = float(np.asarray(flags, dtype=np.float32).mean())
        return result

    def episode_worlds(self, brain, world_genomes, schedules) -> dict:
        states, berm, terrace = self._seed_worlds(schedules, brain, 1)
        return self._summarize(self._rollout(brain)(states, world_genomes, berm, terrace))

    def episode_worlds_pair(self, brain, genomes_a, genomes_b, schedules) -> tuple[dict, dict]:
        """Evaluate two genome sets on the same seeds in one batched launch."""
        states, berm, terrace = self._seed_worlds(schedules, brain, 1)
        both = lambda x: jnp.concatenate([x, x], axis=0)  # noqa: E731
        out = self._rollout(brain)(
            jax.tree.map(both, states),
            jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), genomes_a, genomes_b),
            both(berm),
            both(terrace),
        )
        half = len(schedules)
        return self._summarize(tuple(x[:half] for x in out)), self._summarize(tuple(x[half:] for x in out))


def _judge_pass(ev: dict, ko: dict, baselines: dict) -> bool:
    """Stage 3 pass bar, judged on the best checkpoint metrics."""
    return bool(
        ev["food"] > 0
        and ev["food"] >= 1.3 * baselines["reactive_food"]
        and ev["food"] >= 1.3 * baselines["wait_food"]
        and ev["food"] > ko["food"]
        and ev["chain_verified"] >= 0.5
    )


def _checkpoint_key(ev: dict, ko: dict, baselines: dict) -> tuple[bool, float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (_judge_pass(ev, ko, baselines), float(ev["food"]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 3 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        pop=64,
        agents_per_world=1,
        eval_seeds=8,
        steps=500,
        physics_ticks=4,
        survival_weight=0.005,
        grid=[16, 10, 16],
        gens=200,
        out_dir=Path("runs/stage3"),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 4, 1, 2
        args.seeds, args.eval_seeds, args.eval_every = 2, 2, 1
        args.steps, args.gens, args.grid = 20, 2, [12, 8, 12]
        args.physics_ticks = 1
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if args.agents_per_world != 1:
        p.error("Stage 3 is solo-only: --agents-per-world must be 1")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop; --seeds/--eval-seeds/--eval-every/--gens/--steps must be 1 or more")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    return args


def _stage3_baselines(args: argparse.Namespace, evaluator, agents: int, eval_schedules) -> dict:
    """Return scripted-baseline foods/chains; all zero under `--smoke`."""
    baselines = {}
    if args.smoke:  # scripted rollout compiles cost 25-44 s each on CPU; the real run evaluates baselines
        for name in ("random", "reactive", "wait", "chain_agent"):
            baselines[f"{name}_food"] = 0.0
            baselines[f"{name}_chain_frac"] = 0.0
        return baselines
    random_out = evaluator.episode_worlds(
        RandomAgent(), jnp.zeros((args.eval_seeds, agents), jnp.float32), eval_schedules
    )
    baselines.update(random_food=random_out["food"], random_chain_frac=random_out["chain_verified"])
    for name, agent in (("reactive", ReactiveForager()), ("wait", WaitNearWater()), ("chain_agent", ChainAgent())):
        params = batched_params(agent.default_params(), agents)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.eval_seeds,) + x.shape), params)
        out = evaluator.episode_worlds(agent, genomes, eval_schedules)
        baselines.update({f"{name}_food": out["food"], f"{name}_chain_frac": out["chain_verified"]})
    return baselines


def _setup(args: argparse.Namespace):
    """Build Stage 3 brain/evaluator/baselines and the starting population."""
    chem = compile_catalog(CATALOG_DIR)
    init_genome, brain_cfg = load_init_genome(args.init_genome, matter_brain_config())
    brain = GrowingBrain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(args.grid[0], args.grid[1], args.grid[2]),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
    )
    evaluator = _Evaluator(chem, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    agents = args.agents_per_world
    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_schedules = [(EVAL_SEED_BASE + i, i % 4, eval_keys[i]) for i in range(args.eval_seeds)]
    baselines = _stage3_baselines(args, evaluator, agents, eval_schedules)
    mutate = growing_mutator(brain_cfg)
    genomes = initial_population(brain, init_genome, args.pop, args.seed, mutate, args.mut_std)
    return SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        evaluator=evaluator,
        groups=groups,
        agents=agents,
        eval_schedules=eval_schedules,
        baselines=baselines,
        out_dir=resolve_out_dir(args),
        mutate=mutate,
        genomes=genomes,
        h_max=int(brain_cfg["GROW_HIDDEN_MAX"]),
    )


def _train_step(ctx, gen: int, genomes):
    """Run one Stage 3 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
    schedules = [((args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD, s % 4, train_keys[s]) for s in range(args.seeds)]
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
        "train_berm_dug_frac": float(flag_means[0]),
        "train_water_frac": float(flag_means[1]),
        "train_chain_frac": float(flag_means[5]),
    }
    return fitness, row


def _evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome plastic vs knockout on eval seeds."""
    args = ctx.args
    tiled = tile_genome(best_single, args.eval_seeds * ctx.agents)
    worlds = jax.tree.map(lambda x: x.reshape((args.eval_seeds, ctx.agents) + x.shape[1:]), tiled)
    ko_tiled = tile_genome(learning_off(best_single), args.eval_seeds * ctx.agents)
    ko_worlds = jax.tree.map(lambda x: x.reshape((args.eval_seeds, ctx.agents) + x.shape[1:]), ko_tiled)
    ev, ko = ctx.evaluator.episode_worlds_pair(ctx.brain, worlds, ko_worlds, ctx.eval_schedules)
    meta = {
        "gen": gen,
        "eval_food_plastic": ev["food"],
        "eval_chain_frac": ev["chain_verified"],
        "eval_food_knockout": ko["food"],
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
        },
        key=_checkpoint_key(ev, ko, ctx.baselines),
        payload=(ev, ko),
        checkpoint_meta=meta,
    )


def _format_row(row: dict) -> str:
    """Render one Stage 3 history row as its per-generation print line."""
    eval_bit = (
        f" eval={row['eval_food_plastic']:.2f}/{row['eval_chain_frac']:.2f}/{row['eval_food_knockout']:.2f}"
        if "eval_food_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} berm={row['train_berm_dug_frac']:.2f} "
        f"water={row['train_water_frac']:.2f} chain={row['train_chain_frac']:.2f} "
        f"hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
        f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{eval_bit}"
    )


def _build_summary(ctx, result, started: float):
    """Return the Stage 3 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:
        raise RuntimeError("no evaluation ran")
    final_ev, final_ko = result.last_payload
    best_ev, best_ko = result.best_payload
    reactive_food = ctx.baselines["reactive_food"]
    wait_food = ctx.baselines["wait_food"]
    stage3_pass = _judge_pass(best_ev, best_ko, ctx.baselines)
    summary = {
        "stage3_pass": stage3_pass,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen),
        "final_eval_food_plastic": final_ev["food"],
        "final_eval_food_knockout": final_ko["food"],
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
        f"final_food={final_ev['food']:.3f} final_ko={final_ko['food']:.3f} "
        f"chain={best_ev['chain_verified']:.3f} reactive={reactive_food:.3f} wait={wait_food:.3f} "
        f"random={ctx.baselines['random_food']:.3f} chain_agent={ctx.baselines['chain_agent_food']:.3f}"
    )
    return summary, line


def main(argv: list[str] | None = None) -> int:
    """Run Stage 3 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
    environment = capture_run_environment(argv)
    ctx = _setup(args)
    result = run_stage_loop(
        args=args,
        brain_cfg=ctx.brain_cfg,
        mutate_fn=ctx.mutate,
        genomes=ctx.genomes,
        out_dir=ctx.out_dir,
        started=started,
        train_step=lambda gen, g: _train_step(ctx, gen, g),
        evaluate_best=lambda gen, best, g: _evaluate_best(ctx, gen, best, g),
        format_row=_format_row,
        h_max=ctx.h_max,
    )
    summary, line = _build_summary(ctx, result, started)
    print(line)
    summary["manifest"] = complete_run_manifest(environment, args, ctx.brain_cfg)
    write_summary(ctx.out_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
