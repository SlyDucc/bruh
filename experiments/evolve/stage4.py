"""Stage 4 building evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on solo rotated dam worlds. Fitness is food plus a tiny survival
tie-breaker; held-out eval compares placing allowed, placing denied, and plasticity off. No material shaping.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from evolutionary_neural_networks.scenarios.tasks.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder, RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states, grouped, single_grouped
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    add_common_stage_args,
    arm_summary_fields,
    initial_population,
    load_init_genome,
    resolve_out_dir,
    run_stage_loop,
    write_summary,
)
from evolutionary_neural_networks.scenarios.tasks.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EVAL_SEED_BASE, SEED_MOD = 40_000, 10_000
FLAG_NAMES = ("placed", "dam_standing", "water_retained", "building_verified")
_FLAG_FIELDS = (
    ("placed_mean", "placed"),
    ("dam_standing_frac", "dam_standing"),
    ("water_retained_frac", "water_retained"),
    ("building_verified_frac", "building_verified"),
)
MAX_WORLDS = 256  # rollout launch chunk cap; per-world results are chunk-invariant


class _Evaluator:
    def __init__(
        self,
        chem,
        grid: Config,
        inventory_size: int,
        steps: int,
        physics_ticks: int,
        breach_width: int = 2,
        n_bricks: int = 4,
    ):
        self._chem = chem
        self._grid = grid
        self._inventory_size = int(inventory_size)
        self._steps = int(steps)
        self._physics_ticks = int(physics_ticks)
        self._breach_width = int(breach_width)
        self._n_bricks = int(n_bricks)
        self._rollouts: dict[tuple[int, bool], object] = {}

    def _cfg(self, allow_place: bool) -> WorldConfig:
        body = BodyConfig(inventory_size=self._inventory_size, allow_place=allow_place)
        return WorldConfig(grid=self._grid, body=body, max_agents=1, physics_ticks=self._physics_ticks)

    def _rollout(self, brain, allow_place: bool):
        cache_key = (id(brain), allow_place)
        if cache_key not in self._rollouts:
            self._rollouts[cache_key] = make_building_rollout(self._chem, brain, self._cfg(allow_place), self._steps)
        return self._rollouts[cache_key]

    def _seed_worlds(self, schedules, brain, groups: int, allow_place: bool):
        """Build stacked states for all seeds under one traced-spawn jit."""
        cells_list, spawns, breaches, gardens, keys = [], [], [], [], []
        for seed, side, key in schedules:
            cells, spawn, meta = build_building_cells(
                self._grid,
                self._chem,
                int(seed),
                int(side),
                breach_width=self._breach_width,
                n_bricks=self._n_bricks,
            )
            cells_list.append(cells)
            spawns.append(spawn)
            breaches.append(np.asarray(meta["breach_mask"]))
            gardens.append(np.asarray(meta["garden_soil_mask"]))
            keys.append(key)
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells_list)
        spawn_batch = jnp.asarray(np.concatenate(spawns, axis=0), jnp.int32).reshape(len(schedules), -1, 3)
        cfg = self._cfg(allow_place)
        states = build_batched_states(cfg, self._chem, brain, cells_batch, spawn_batch, jnp.stack(keys), groups)
        return states, jnp.stack(breaches), jnp.stack(gardens)

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        seeds = len(schedules)
        states, breach, garden = self._seed_worlds(schedules, brain, groups, True)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped_genomes)
        genomes = jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), genomes)
        breach_r = jnp.broadcast_to(breach[:, None], (seeds, groups) + breach.shape[1:]).reshape(
            (seeds * groups,) + breach.shape[1:]
        )
        garden_r = jnp.broadcast_to(garden[:, None], (seeds, groups) + garden.shape[1:]).reshape(
            (seeds * groups,) + garden.shape[1:]
        )
        rollout = self._rollout(brain, True)
        foods, alives, flag_rows = [], [], []
        for start in range(0, seeds * groups, MAX_WORLDS):
            stop = min(start + MAX_WORLDS, seeds * groups)

            def sub(x, start=start, stop=stop):
                return x[start:stop]

            out = rollout(
                jax.tree.map(sub, states), jax.tree.map(sub, genomes), breach_r[start:stop], garden_r[start:stop]
            )
            foods.append(np.asarray(out[0], dtype=np.float32))
            alives.append(np.asarray(out[1], dtype=np.float32))
            flag_rows.append(np.stack([np.asarray(f, dtype=np.float32) for f in out[2:]], axis=-1))
        return (
            np.concatenate(foods).reshape(seeds, groups, 1),
            np.concatenate(alives).reshape(seeds, groups, 1),
            np.concatenate(flag_rows).reshape(seeds, groups, -1),
        )

    @staticmethod
    def _summarize(out) -> dict:
        result = {"food": float(np.asarray(out[0]).mean()), "alive_steps": float(np.asarray(out[1]).mean())}
        for name, flags in zip(FLAG_NAMES, out[2:], strict=True):
            result[name] = float(np.asarray(flags, dtype=np.float32).mean())
        return result

    def episode_worlds(self, brain, world_genomes, schedules, allow_place: bool = True) -> dict:
        states, breach, garden = self._seed_worlds(schedules, brain, 1, allow_place)
        return self._summarize(self._rollout(brain, allow_place)(states, world_genomes, breach, garden))

    def episode_worlds_pair(self, brain, genomes_a, genomes_b, schedules) -> tuple[dict, dict]:
        """Evaluate plastic and knockout genomes in one batched launch."""
        states, breach, garden = self._seed_worlds(schedules, brain, 1, True)
        both = lambda x: jnp.concatenate([x, x], axis=0)  # noqa: E731
        out = self._rollout(brain, True)(
            jax.tree.map(both, states),
            jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), genomes_a, genomes_b),
            both(breach),
            both(garden),
        )
        half = len(schedules)
        return self._summarize(tuple(x[:half] for x in out)), self._summarize(tuple(x[half:] for x in out))


def _ratio(numerator: float, denominator: float) -> float:
    """Return the causal ratio, infinite when only the numerator is positive."""
    return numerator / denominator if denominator > 0 else (float("inf") if numerator > 0 else 0.0)


def _judge_pass(ev: dict, no_place: dict, ko: dict) -> bool:
    """Stage 4 pass bar, judged on the best checkpoint metrics."""
    return bool(
        ev["food"] > 0
        and ev["food"] > ko["food"]
        and ev["building_verified"] >= 0.5
        and (_ratio(ev["food"], no_place["food"]) >= 1.5 or _ratio(ev["alive_steps"], no_place["alive_steps"]) >= 1.5)
    )


def _checkpoint_key(ev: dict, no_place: dict, ko: dict) -> tuple[bool, bool, float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (_judge_pass(ev, no_place, ko), bool(ev["building_verified"] >= 0.5), float(ev["food"]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 4 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        steps=500,
        out_dir=Path("experiments/results/stage4"),
        after_physics=(
            lambda parser: parser.add_argument("--inventory-size", type=int, default=4),
            lambda parser: parser.add_argument("--breach-width", type=int, choices=(1, 2), default=2),
            lambda parser: parser.add_argument("--bricks", type=int, default=4),
            lambda parser: parser.add_argument("--mix-fresh-frac", type=float, default=0.0),
        ),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 4, 1, 2
        args.seeds, args.eval_seeds, args.eval_every = 2, 2, 1
        args.steps, args.gens, args.grid = 20, 2, [14, 8, 14]
        args.physics_ticks = 1
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if args.agents_per_world != 1:
        p.error("Stage 4 is solo-only: --agents-per-world must be 1")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop; --seeds/--eval-seeds/--eval-every/--gens/--steps must be 1 or more")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    if args.bricks < 1 or not 0.0 <= args.mix_fresh_frac <= 1.0:
        p.error("--bricks must be 1 or more and --mix-fresh-frac must lie in [0, 1]")
    return args


def _stage4_baselines(args: argparse.Namespace, evaluator, agents: int, eval_schedules) -> dict:
    """Return random/dam-builder baseline foods; all zero under `--smoke`."""
    baselines = {}
    if args.smoke:  # scripted rollout compiles dominate CPU smoke time; the real run evaluates baselines
        for name in ("random", "dam_builder", "dam_builder_no_place"):
            baselines[f"{name}_food"] = 0.0
            baselines[f"{name}_verified_frac"] = 0.0
        return baselines
    random_out = evaluator.episode_worlds(
        RandomAgent(), jnp.zeros((args.eval_seeds, agents), jnp.float32), eval_schedules
    )
    baselines["random_food"] = random_out["food"]
    baselines["random_verified_frac"] = random_out["building_verified"]
    dam_builder = DamBuilder()
    dam_params = batched_params(dam_builder.default_params(), agents)
    dam_genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.eval_seeds,) + x.shape), dam_params)
    for suffix, allow_place in (("", True), ("_no_place", False)):
        out = evaluator.episode_worlds(dam_builder, dam_genomes, eval_schedules, allow_place=allow_place)
        baselines[f"dam_builder{suffix}_food"] = out["food"]
        baselines[f"dam_builder{suffix}_verified_frac"] = out["building_verified"]
    return baselines


def _setup(args: argparse.Namespace):
    """Build Stage 4 brain/evaluator/baselines and the starting population."""
    chem = compile_catalog(CATALOG_DIR)
    init_genome, brain_cfg = load_init_genome(args.init_genome, matter_brain_config())
    brain = GrowingBrain(brain_cfg)
    grid = Config(args.grid[0], args.grid[1], args.grid[2])
    evaluator = _Evaluator(
        chem, grid, args.inventory_size, args.steps, args.physics_ticks, args.breach_width, args.bricks
    )
    groups, agents = args.pop // args.agents_per_world, args.agents_per_world
    eval_keys = jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds)
    eval_schedules = [(EVAL_SEED_BASE + i, i % 4, eval_keys[i]) for i in range(args.eval_seeds)]
    baselines = _stage4_baselines(args, evaluator, agents, eval_schedules)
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
        out_dir=resolve_out_dir(args),
        mutate=mutate,
        genomes=genomes,
        h_max=int(brain_cfg["GROW_HIDDEN_MAX"]),
    )


def _train_step(ctx, gen: int, genomes):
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
    for idx, (suffix, _key) in enumerate(_FLAG_FIELDS):
        row[f"train_{suffix}"] = float(flag_means[idx])
    return fitness, row


def _evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome with placing allowed/denied/off."""
    worlds = single_grouped(best_single, ctx.agents, ctx.args.eval_seeds)
    no_place = ctx.evaluator.episode_worlds(ctx.brain, worlds, ctx.eval_schedules, allow_place=False)
    ko_worlds = single_grouped(learning_off(best_single), ctx.agents, ctx.args.eval_seeds)
    ev, ko = ctx.evaluator.episode_worlds_pair(ctx.brain, worlds, ko_worlds, ctx.eval_schedules)
    row_updates = arm_summary_fields("", ev, no_place, ko, _FLAG_FIELDS)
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
        key=_checkpoint_key(ev, no_place, ko),
        payload=(ev, no_place, ko),
        checkpoint_meta=meta,
    )


def _format_row(row: dict) -> str:
    """Render one Stage 4 history row as its per-generation print line."""
    bit = (
        f" eval={row['eval_food_plastic']:.2f}/{row['eval_building_verified_frac']:.2f}"
        f"/{row['eval_food_no_place']:.2f}/{row['eval_food_knockout']:.2f}"
        if "eval_food_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} placed={row['train_placed_mean']:.2f} "
        f"dam={row['train_dam_standing_frac']:.2f} water={row['train_water_retained_frac']:.2f} "
        f"verified={row['train_building_verified_frac']:.2f} hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
        f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{bit}"
    )


def _build_summary(ctx, result, started: float):
    """Return the Stage 4 summary dict and its final print line."""
    if result.last_payload is None:
        raise RuntimeError("no evaluation ran")
    final_ev, final_no_place, final_ko = result.last_payload
    best_ev, best_no_place, best_ko = result.best_payload if result.best_payload is not None else result.last_payload
    food_ratio = _ratio(best_ev["food"], best_no_place["food"])
    alive_ratio = _ratio(best_ev["alive_steps"], best_no_place["alive_steps"])
    stage4_pass = _judge_pass(best_ev, best_no_place, best_ko)
    summary = {
        "stage4_pass": stage4_pass,
        "judged_checkpoint": "best",
        "best_gen": int(result.best_gen) if result.best_gen is not None else None,
        **arm_summary_fields("final", final_ev, final_no_place, final_ko, _FLAG_FIELDS),
        **arm_summary_fields("best", best_ev, best_no_place, best_ko, _FLAG_FIELDS),
        "food_ratio_vs_no_place": food_ratio,
        "alive_ratio_vs_no_place": alive_ratio,
        **ctx.baselines,
        "seed": ctx.args.seed,
        "pop": ctx.args.pop,
        "agents_per_world": ctx.agents,
        "inventory_size": ctx.args.inventory_size,
        "breach_width": ctx.args.breach_width,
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
        f"alive_ratio={alive_ratio:.3f} dam_builder={ctx.baselines['dam_builder_food']:.3f} "
        f"random={ctx.baselines['random_food']:.3f}"
    )
    return summary, line


def main(argv: list[str] | None = None) -> int:
    """Run Stage 4 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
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
    write_summary(ctx.out_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
