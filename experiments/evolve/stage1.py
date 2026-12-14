"""Stage 1 foraging evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on seeded ecosystem worlds.
Fitness per genome is mean episode food plus a survival term, reduced
over the train seeds. The population splits into consecutive groups
of `--agents-per-world` genomes sharing one world per train seed, so
every genome sees the same seed set, cells, and spawns per seed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainAction, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.agents.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, run_steps
from evolutionary_neural_networks.scenarios.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    grouped,
    single_grouped,
)
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    add_common_stage_args,
    initial_population,
    resolve_out_dir,
    run_stage_loop,
    write_summary,
)
from evolutionary_neural_networks.scenarios.tasks.ecosystem import build_ecosystem_cells

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EVAL_SEED_BASE = 10_000
TRAIN_SEED_MOD = 10_000
MAX_WORLDS = 256  # rollout launch chunk cap; per-world results are chunk-invariant


def _checkpoint_key(eval_food_plastic: float) -> tuple[float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (float(eval_food_plastic),)


def _judge_pass(best_food: float, best_knockout: float, random_food: float) -> bool:
    """Stage 1 pass bar, judged on the best checkpoint metrics."""
    return bool(best_food > 0 and best_food >= 3.0 * random_food and best_knockout < best_food)


class _RandomBrain:
    """Fallback random baseline: uniform logits, seeded by the carry key."""

    def initialize_carry(self, key, obs):
        return key

    def apply(self, genome, carry, obs):
        use_key, next_key = jax.random.split(carry)
        logits = jax.random.uniform(use_key, (N_ACTIONS,), jnp.float32) * 2.0 - 1.0
        return BrainAction(logits=logits), next_key


def _spawn_pos(cells, chem, count: int) -> np.ndarray:
    """Return `count` evenly picked passable cells above a safe solid floor."""
    material = np.asarray(cells.material, dtype=np.uint8)
    passable = np.asarray(is_passable(jnp.asarray(material, jnp.uint8), chem), dtype=bool)
    fire_id = chem.names.index("fire")
    water_id = chem.names.index("water")
    below_passable = np.ones_like(passable)
    below_passable[:, 1:, :] = passable[:, :-1, :]
    below_material = np.pad(material, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1, :]
    interior = np.zeros_like(passable)
    interior[1:-1, 1:-1, 1:-1] = True
    safe = interior & passable & ~below_passable & (below_material != fire_id) & (below_material != water_id)
    safe &= (material != fire_id) & (material != water_id)
    spots = np.argwhere(safe).astype(np.int32)
    if len(spots) < count:
        raise ValueError(f"only {len(spots)} spawn cells for {count} agents on this grid and seed")
    if count == 1:
        picks = [len(spots) // 2]
    else:
        picks = np.rint(np.linspace(0, len(spots) - 1, count)).astype(int)
    return spots[picks]


class _Evaluator:
    """Runs grouped genomes over seeded worlds and reduces episode metrics."""

    def __init__(self, chem, world_cfg: WorldConfig, steps: int):
        self._chem = chem
        self._cfg = world_cfg
        self._steps = int(steps)
        self._rollouts: dict[int, object] = {}

    def _rollout(self, brain):
        if id(brain) not in self._rollouts:
            chem, cfg, steps = self._chem, self._cfg, self._steps

            @jax.jit
            def run(states, genomes):
                return jax.vmap(lambda s, g: run_steps(s, g, chem, brain, cfg, steps, rate_start_tick=0))(
                    states, genomes
                )

            self._rollouts[id(brain)] = run
        return self._rollouts[id(brain)]

    def _seed_worlds(self, seed_keys, brain, groups: int):
        """Build stacked states for all seeds under one traced-spawn jit."""
        cells_list, spawns, keys = [], [], []
        for seed, key in seed_keys:
            cells = build_ecosystem_cells(self._cfg.grid, self._chem, int(seed))
            cells_list.append(cells)
            spawns.append(_spawn_pos(cells, self._chem, int(self._cfg.max_agents)))
            keys.append(key)
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells_list)
        spawn_batch = jnp.asarray(np.stack(spawns), jnp.int32)
        return build_batched_states(self._cfg, self._chem, brain, cells_batch, spawn_batch, jnp.stack(keys), groups)

    def _food_alive(self, brain, states, genomes):
        """Roll out flat worlds in chunks; return per-world (food, alive) sums."""
        foods, alives = [], []
        total = int(jax.tree.leaves(states)[0].shape[0])
        for start in range(0, total, MAX_WORLDS):
            stop = min(start + MAX_WORLDS, total)

            def sub(x, start=start, stop=stop):
                return x[start:stop]

            _final, stacked = self._rollout(brain)(jax.tree.map(sub, states), jax.tree.map(sub, genomes))
            foods.append(np.asarray(stacked["food_eaten"].sum(axis=1), dtype=np.float32))
            alives.append(np.asarray(stacked["alive"].sum(axis=1), dtype=np.float32))
        return np.concatenate(foods), np.concatenate(alives)

    def episode(self, brain, grouped_genomes, seed_keys: list[tuple[int, object]]):
        """Return `(food, alive_steps)` arrays of shape `(seeds, groups, agents)`."""
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        seeds = len(seed_keys)
        states = self._seed_worlds(seed_keys, brain, groups)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped_genomes)
        genomes = jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), genomes)
        food, alive = self._food_alive(brain, states, genomes)
        agents = int(self._cfg.max_agents)
        return food.reshape(seeds, groups, agents), alive.reshape(seeds, groups, agents)

    def episode_pair_mean(self, brain, grouped_a, grouped_b, seed_keys) -> tuple[float, float]:
        """Mean per-agent food for two grouped genome sets in one batched launch."""
        groups = int(jax.tree.leaves(grouped_a)[0].shape[0])
        seeds = len(seed_keys)
        states = self._seed_worlds(seed_keys, brain, groups)
        both_states = jax.tree.map(lambda x: jnp.concatenate([x, x], axis=0), states)

        def tiled(grouped):
            g = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped)
            return jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), g)

        genomes = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), tiled(grouped_a), tiled(grouped_b))
        food, _alive = self._food_alive(brain, both_states, genomes)
        half = seeds * groups
        return float(food[:half].mean()), float(food[half:].mean())


def _eval_mean_food(evaluator: _Evaluator, brain, grouped_genomes, seed_keys) -> float:
    """Mean per-agent episode food over seeds and agents for grouped genomes."""
    food, _alive = evaluator.episode(brain, grouped_genomes, seed_keys)
    return float(food.mean())


def _baseline_brains():
    """Return `(random_brain, random_name, reactive_brain_or_none)`."""
    try:
        from evolutionary_neural_networks.matter import scripted
    except ImportError:
        return _RandomBrain(), "local-random", None
    reactive = getattr(scripted, "ReactiveForager", None)
    return scripted.RandomAgent(), "matter.scripted.RandomAgent", (reactive() if reactive else None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 1 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        pop=64,
        agents_per_world=8,
        eval_seeds=4,
        steps=400,
        physics_ticks=4,
        survival_weight=0.05,
        survival_position="after_seed",
        grid=[32, 16, 32],
        gens=60,
        init_genome=False,
        out_dir=Path("runs/stage1"),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 8, 4, 2
        args.seeds, args.eval_seeds, args.eval_every = 1, 1, 1
        args.steps, args.gens, args.grid = 20, 2, [8, 8, 8]
        args.physics_ticks = 1  # ticks unroll into the graph; 4 cannot meet the 60 s CPU bar
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    return args


def _stage1_baselines(evaluator, agents_per_world: int, eval_pairs):
    """Return `(random_food, random_name, reactive_food)` on the eval seeds."""
    random_brain, random_name, reactive_brain = _baseline_brains()
    random_grouped = jnp.zeros((1, agents_per_world), jnp.float32)
    try:
        random_food = _eval_mean_food(evaluator, random_brain, random_grouped, eval_pairs)
    except Exception as exc:  # scripted agent interface mismatch: fall back locally
        print(f"baseline {random_name} unusable ({exc}); using local random brain")
        random_brain, random_name = _RandomBrain(), "local-random"
        random_food = _eval_mean_food(evaluator, random_brain, random_grouped, eval_pairs)
    reactive_food = None
    if reactive_brain is not None:
        try:
            reactive_food = _eval_mean_food(evaluator, reactive_brain, random_grouped, eval_pairs)
        except Exception as exc:
            print(f"ReactiveForager unusable ({exc}); skipping reactive baseline")
    return random_food, random_name, reactive_food


def _setup(args: argparse.Namespace):
    """Build the Stage 1 brain, evaluator, baselines, and starting population."""
    chem = compile_catalog(CATALOG_DIR)
    brain_cfg = matter_brain_config()
    brain = GrowingBrain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(args.grid[0], args.grid[1], args.grid[2]),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
    )
    evaluator = _Evaluator(chem, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_pairs = list(zip([EVAL_SEED_BASE + i for i in range(args.eval_seeds)], eval_keys, strict=True))
    random_food, random_name, reactive_food = _stage1_baselines(evaluator, args.agents_per_world, eval_pairs)
    mutate = growing_mutator(brain_cfg)
    genomes = initial_population(brain, None, args.pop, args.seed, mutate, args.mut_std)
    return SimpleNamespace(
        args=args,
        brain_cfg=brain_cfg,
        brain=brain,
        evaluator=evaluator,
        groups=groups,
        eval_pairs=eval_pairs,
        random_food=random_food,
        random_name=random_name,
        reactive_food=reactive_food,
        out_dir=resolve_out_dir(args),
        mutate=mutate,
        genomes=genomes,
        h_max=int(brain_cfg["GROW_HIDDEN_MAX"]),
    )


def _train_step(ctx, gen: int, genomes):
    """Run one Stage 1 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    train_seeds = [(args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD for s in range(args.seeds)]
    train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
    train_pairs = list(zip(train_seeds, train_keys, strict=True))
    food, alive = ctx.evaluator.episode(ctx.brain, grouped(genomes, ctx.groups, args.agents_per_world), train_pairs)
    food_per = food.mean(axis=0).reshape(-1)
    alive_per = alive.mean(axis=0).reshape(-1)
    fitness = food_per + args.survival_weight * alive_per
    row = {
        "food_mean": float(food_per.mean()),
        "food_best": float(food_per.max()),
        "fitness_mean": float(fitness.mean()),
        "fitness_best": float(fitness.max()),
        "alive_frac": float((alive_per / args.steps).mean()),
    }
    return fitness, row


def _evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome plastic vs knockout on eval seeds."""
    args = ctx.args
    plastic_single = single_grouped(best_single, args.agents_per_world, ctx.groups)
    knockout_single = single_grouped(learning_off(best_single), args.agents_per_world, ctx.groups)
    eval_plastic, eval_knockout = ctx.evaluator.episode_pair_mean(
        ctx.brain, plastic_single, knockout_single, ctx.eval_pairs
    )
    meta = {
        "gen": gen,
        "eval_food_plastic": eval_plastic,
        "eval_food_knockout": eval_knockout,
        "random_food": ctx.random_food,
        "seed": args.seed,
    }
    return CheckpointOutcome(
        row_updates={"eval_food_plastic": eval_plastic, "eval_food_knockout": eval_knockout},
        key=_checkpoint_key(eval_plastic),
        payload=(eval_plastic, eval_knockout),
        checkpoint_meta=meta,
    )


def _format_row(row: dict) -> str:
    """Render one Stage 1 history row as its per-generation print line."""
    return (
        f"gen {row['gen']} elapsed={row['elapsed_s']:.1f}s food_mean={row['food_mean']:.3f} "
        f"food_best={row['food_best']:.3f} fitness_mean={row['fitness_mean']:.3f} "
        f"alive_frac={row['alive_frac']:.3f} hidden_mean={row['hidden_mean']:.1f} "
        f"hidden_max={row['hidden_max']:.0f} near_cap={row['hidden_near_cap_frac']:.2f} "
        f"syn_mean={row['synapses_mean']:.1f} syn_max={row['synapses_max']:.0f}"
        + (
            f" eval_plastic={row['eval_food_plastic']:.3f} eval_knockout={row['eval_food_knockout']:.3f}"
            if "eval_food_plastic" in row
            else ""
        )
    )


def _build_summary(ctx, result, started: float):
    """Return the Stage 1 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    saved_eval_plastic, saved_eval_knockout = result.best_payload
    last_eval_plastic, last_eval_knockout = result.last_payload
    ratio = saved_eval_plastic / ctx.random_food if ctx.random_food > 0 else float("inf")
    stage1_pass = _judge_pass(saved_eval_plastic, saved_eval_knockout, ctx.random_food)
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
    }
    line = (
        f"stage1_pass={stage1_pass} eval_plastic={saved_eval_plastic:.3f} "
        f"eval_knockout={saved_eval_knockout:.3f} random={ctx.random_food:.3f} "
        f"ratio_vs_random={summary['ratio_vs_random']}"
    )
    return summary, line


def main(argv: list[str] | None = None) -> int:
    """Run Stage 1 evolution and return 0."""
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
