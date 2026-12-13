"""Stage 2 forage-under-change evolution in the material world (ADR 0013).

Fitness per genome is mean post-shift food plus weighted pre-shift food and survival over balanced-polarity
train seeds. The population splits into groups of `--agents-per-world` genomes sharing one world per seed.
Optional `--init-genome` warm-starts slot 0 from a saved genome (Stage 1 best) with mutated children.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.tasks.stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    make_stage2_rollout,
    stage2_chems,
)

from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import AdaptiveForager, FixedForager, RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig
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
from evolutionary_neural_networks.scenarios.tasks.stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    make_stage2_rollout,
    stage2_chems,
)

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EVAL_SEED_BASE, TRAIN_SEED_MOD = 20_000, 10_000
MAX_WORLDS = 256  # rollout launch chunk cap; per-world results are chunk-invariant


def _checkpoint_key(eval_post_plastic: float) -> tuple[float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (float(eval_post_plastic),)


def _judge_pass(best_post: float, best_knockout_post: float, random_post: float) -> bool:
    """Stage 2 pass bar, judged on the best checkpoint metrics."""
    return bool(best_post > 0 and best_post >= 1.5 * best_knockout_post and best_post >= 3.0 * random_post)


class _Evaluator:
    """Runs grouped or per-seed worlds through the Stage 2 rollout."""

    def __init__(self, chem_a, chem_b, world_cfg: WorldConfig, steps: int):
        self._chem_a, self._chem_b, self._cfg, self._steps = chem_a, chem_b, world_cfg, int(steps)
        self._rollouts: dict[int, object] = {}

    def _rollout(self, brain):
        if id(brain) not in self._rollouts:
            self._rollouts[id(brain)] = make_stage2_rollout(self._chem_a, self._chem_b, brain, self._cfg, self._steps)
        return self._rollouts[id(brain)]

    def _seed_worlds(self, schedules, brain, groups: int):
        """Build stacked states for all seeds under one traced-spawn jit."""
        cells_list, spawns, keys = [], [], []
        for seed, key, _p, _s in schedules:
            cells, spawn = build_stage2_cells(self._cfg.grid, self._chem_a, int(seed), int(self._cfg.max_agents))
            cells_list.append(cells)
            spawns.append(spawn)
            keys.append(key)
        cells_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *cells_list)
        spawn_batch = jnp.asarray(np.stack(spawns), jnp.int32)
        states = build_batched_states(self._cfg, self._chem_a, brain, cells_batch, spawn_batch, jnp.stack(keys), groups)
        pol = jnp.repeat(jnp.asarray([s[2] for s in schedules], jnp.int32), groups)
        shifts = jnp.repeat(jnp.asarray([s[3] for s in schedules], jnp.int32), groups)
        return states, pol, shifts

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        seeds = len(schedules)
        states, pol, shifts = self._seed_worlds(schedules, brain, groups)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (seeds,) + x.shape), grouped_genomes)
        genomes = jax.tree.map(lambda x: x.reshape((seeds * groups,) + x.shape[2:]), genomes)
        rollout = self._rollout(brain)
        pres, posts, alives = [], [], []
        for start in range(0, seeds * groups, MAX_WORLDS):
            stop = min(start + MAX_WORLDS, seeds * groups)

            def sub(x, start=start, stop=stop):
                return x[start:stop]

            pre, post, alive = rollout(
                jax.tree.map(sub, states), jax.tree.map(sub, genomes), pol[start:stop], shifts[start:stop]
            )
            pres.append(np.asarray(pre, dtype=np.float32))
            posts.append(np.asarray(post, dtype=np.float32))
            alives.append(np.asarray(alive, dtype=np.float32))
        agents = int(self._cfg.max_agents)
        shape = (seeds, groups, agents)
        return (
            np.concatenate(pres).reshape(shape),
            np.concatenate(posts).reshape(shape),
            np.concatenate(alives).reshape(shape),
        )

    @staticmethod
    def _means(out) -> tuple[float, float, float]:
        return tuple(float(np.asarray(x).mean()) for x in out)

    def episode_worlds(self, brain, world_genomes, schedules):
        states, pol, shifts = self._seed_worlds(schedules, brain, 1)
        return self._means(self._rollout(brain)(states, world_genomes, pol, shifts))

    def episode_worlds_pair(self, brain, genomes_a, genomes_b, schedules):
        """Evaluate plastic and knockout genomes in one batched launch."""
        states, pol, shifts = self._seed_worlds(schedules, brain, 1)
        both = lambda x: jnp.concatenate([x, x], axis=0)  # noqa: E731
        out = self._rollout(brain)(
            jax.tree.map(both, states),
            jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), genomes_a, genomes_b),
            both(pol),
            both(shifts),
        )
        half = len(schedules)
        return self._means(tuple(x[:half] for x in out)), self._means(tuple(x[half:] for x in out))


def _worlds_genomes(single_genome, worlds: int, agents: int):
    tiled = tile_genome(single_genome, worlds * agents)
    return jax.tree.map(lambda x: x.reshape((worlds, agents) + x.shape[1:]), tiled)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 2 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        pop=64,
        agents_per_world=4,
        eval_seeds=8,
        steps=400,
        physics_ticks=4,
        survival_weight=0.005,
        grid=[20, 10, 20],
        gens=150,
        out_dir=Path("experiments/results/stage2"),
        after_steps=(lambda parser: parser.add_argument("--pre-weight", type=float, default=0.25),),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 8, 4, 2
        args.seeds, args.eval_seeds, args.eval_every = 2, 2, 1
        args.steps, args.gens, args.grid = 20, 2, [8, 8, 8]
        args.physics_ticks = 1  # ticks unroll into the graph; keep the CPU smoke under 60 s
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    return args


def _stage2_baselines(evaluator, agents: int, eval_seeds: int, eval_schedules):
    """Return `(random_pre, random_post, baselines)` on the eval schedules."""
    random_pre, random_post, _ra = evaluator.episode_worlds(
        RandomAgent(), jnp.zeros((eval_seeds, agents), jnp.float32), eval_schedules
    )
    baselines = {}
    for name, agent in (("fixed", FixedForager()), ("adaptive", AdaptiveForager())):
        params = batched_params(agent.default_params(), agents)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (eval_seeds,) + x.shape), params)
        pre, post, _alive = evaluator.episode_worlds(agent, genomes, eval_schedules)
        baselines[f"{name}_pre_food"] = pre
        baselines[f"{name}_post_food"] = post
    return random_pre, random_post, baselines


def _setup(args: argparse.Namespace):
    """Build Stage 2 brain/evaluator/baselines and the starting population."""
    chem = compile_catalog(CATALOG_DIR)
    chem_a, chem_b = stage2_chems(chem)
    init_genome, brain_cfg = load_init_genome(args.init_genome, matter_brain_config())
    brain = GrowingBrain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(args.grid[0], args.grid[1], args.grid[2]),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
    )
    evaluator = _Evaluator(chem_a, chem_b, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    agents = args.agents_per_world
    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_schedules = []
    for i in range(args.eval_seeds):
        eval_seed = EVAL_SEED_BASE + i
        polarity, shift = draw_shift_schedule(eval_seed, args.steps, polarity=i % 2)
        eval_schedules.append((eval_seed, eval_keys[i], polarity, shift))  # balanced polarity by index
    random_pre, random_post, baselines = _stage2_baselines(evaluator, agents, args.eval_seeds, eval_schedules)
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
        random_pre=random_pre,
        random_post=random_post,
        baselines=baselines,
        out_dir=resolve_out_dir(args),
        mutate=mutate,
        genomes=genomes,
        h_max=int(brain_cfg["GROW_HIDDEN_MAX"]),
    )


def _train_step(ctx, gen: int, genomes):
    """Run one Stage 2 generation; return `(fitness, history row metrics)`."""
    args = ctx.args
    train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
    schedules = []
    for s in range(args.seeds):
        seed_val = (args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD
        _pol, shift = draw_shift_schedule(seed_val, args.steps, polarity=s % 2)
        schedules.append((seed_val, train_keys[s], s % 2, shift))
    pre, post, alive = ctx.evaluator.episode_grouped(ctx.brain, grouped(genomes, ctx.groups, ctx.agents), schedules)
    pre_per = pre.mean(axis=0).reshape(-1)
    post_per = post.mean(axis=0).reshape(-1)
    alive_per = alive.mean(axis=0).reshape(-1)
    fitness = post_per + args.pre_weight * pre_per + args.survival_weight * alive_per
    row = {
        "pre_food_mean": float(pre_per.mean()),
        "post_food_mean": float(post_per.mean()),
        "post_food_best": float(post_per.max()),
        "fitness_mean": float(fitness.mean()),
        "fitness_best": float(fitness.max()),
        "alive_frac": float((alive_per / args.steps).mean()),
    }
    return fitness, row


def _evaluate_best(ctx, gen: int, best_single, genomes):
    """Score the generation's best genome plastic vs knockout on eval seeds."""
    args = ctx.args
    worlds = _worlds_genomes(best_single, args.eval_seeds, ctx.agents)
    ko_worlds = _worlds_genomes(learning_off(best_single), args.eval_seeds, ctx.agents)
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
        key=_checkpoint_key(eval_post),
        payload=(eval_pre, eval_post, ko_pre, ko_post),
        checkpoint_meta=meta,
    )


def _format_row(row: dict) -> str:
    """Render one Stage 2 history row as its per-generation print line."""
    eval_bit = (
        f" eval_post={row['eval_post_plastic']:.2f} eval_ko={row['eval_post_knockout']:.2f}"
        if "eval_post_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s pre={row['pre_food_mean']:.2f} post={row['post_food_mean']:.2f} "
        f"best={row['post_food_best']:.2f} fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} "
        f"hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} cap={row['hidden_near_cap_frac']:.2f} "
        f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{eval_bit}"
    )


def _build_summary(ctx, result, started: float):
    """Return the Stage 2 summary dict and its final print line."""
    args = ctx.args
    if result.last_payload is None or result.best_payload is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    best_eval_pre, best_eval_post, best_eval_pre_knockout, best_eval_knockout = result.best_payload
    final_pre, final_post, final_ko_pre, final_ko = result.last_payload
    stage2_pass = _judge_pass(best_eval_post, best_eval_knockout, ctx.random_post)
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


def main(argv: list[str] | None = None) -> int:
    """Run Stage 2 evolution and return 0."""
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
