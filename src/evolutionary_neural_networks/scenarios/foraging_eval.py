"""Evaluate Stage 1 foraging runs with matched plastic and knockout conditions."""

from __future__ import annotations

import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainAction, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.agents.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.world import WorldConfig, run_steps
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
from evolutionary_neural_networks.scenarios.tasks.ecosystem import build_ecosystem_cells

EVAL_SEED_BASE = 10_000
TRAIN_SEED_MOD = 10_000
MAX_WORLDS = 256  # rollout launch chunk cap; per-world results are chunk-invariant


def checkpoint_key(eval_food_plastic: float) -> tuple[float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (float(eval_food_plastic),)


def judge_pass(best_food: float, best_knockout: float, random_food: float) -> bool:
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


def spawn_pos(cells, chem, count: int) -> np.ndarray:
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


class ForagingEvaluator:
    """Runs grouped genomes over seeded ecosystem worlds and reduces episode metrics."""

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
            spawns.append(spawn_pos(cells, self._chem, int(self._cfg.max_agents)))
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

        def tiled(grouped_set):
            g = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped_set)
            return jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), g)

        genomes = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), tiled(grouped_a), tiled(grouped_b))
        food, _alive = self._food_alive(brain, both_states, genomes)
        half = seeds * groups
        return float(food[:half].mean()), float(food[half:].mean())


def _eval_mean_food(evaluator: ForagingEvaluator, brain, grouped_genomes, seed_keys) -> float:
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


def _baselines(evaluator: ForagingEvaluator, agents_per_world: int, eval_pairs):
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
            params = single_grouped(reactive_brain.default_params(), agents_per_world, 1)
            reactive_food = _eval_mean_food(evaluator, reactive_brain, params, eval_pairs)
        except Exception as exc:
            print(f"ReactiveForager unusable ({exc}); skipping reactive baseline")
    return random_food, random_name, reactive_food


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
    evaluator = ForagingEvaluator(chem, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_pairs = list(zip([EVAL_SEED_BASE + i for i in range(args.eval_seeds)], eval_keys, strict=True))
    random_food, random_name, reactive_food = _baselines(evaluator, args.agents_per_world, eval_pairs)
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
        mutate=mutate,
        genomes=genomes,
        h_max=brain_cfg.hidden_max,
    )


def train_step(ctx, gen: int, genomes):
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


def evaluate_best(ctx, gen: int, best_single, genomes):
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
        key=checkpoint_key(eval_plastic),
        payload=(eval_plastic, eval_knockout),
        checkpoint_meta=meta,
    )


def build_summary(ctx, result, started: float):
    """Return the Stage 1 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    saved_eval_plastic, saved_eval_knockout = result.best_payload
    last_eval_plastic, last_eval_knockout = result.last_payload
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
    }
    line = (
        f"stage1_pass={stage1_pass} eval_plastic={saved_eval_plastic:.3f} "
        f"eval_knockout={saved_eval_knockout:.3f} random={ctx.random_food:.3f} "
        f"ratio_vs_random={summary['ratio_vs_random']}"
    )
    return summary, line
