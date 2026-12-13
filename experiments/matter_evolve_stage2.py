"""Stage 2 forage-under-change evolution in the material world (ADR 0013).

Fitness per genome is mean post-shift food plus weighted pre-shift food and survival over balanced-polarity
train seeds. The population splits into groups of `--agents-per-world` genomes sharing one world per seed.
Optional `--init-genome` warm-starts slot 0 from a saved genome (Stage 1 best) with mutated children.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off, network_size
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import AdaptiveForager, FixedForager, RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.evolve import evolve_population
from evolutionary_neural_networks.scenarios.genome_io import load_genome, save_genome, tile_genome
from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.stage2 import (
    build_stage2_cells,
    draw_shift_schedule,
    init_population_from_genome,
    make_stage2_rollout,
    stage2_chems,
)
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states

ROOT = Path(__file__).resolve().parents[1]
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
    p.add_argument("--pop", type=int, default=64)
    p.add_argument("--agents-per-world", type=int, default=4)
    p.add_argument("--elites", type=int, default=8)
    p.add_argument("--mut-std", type=float, default=0.05)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--pre-weight", type=float, default=0.25)
    p.add_argument("--survival-weight", type=float, default=0.005)
    p.add_argument("--physics-ticks", type=int, default=4)
    p.add_argument("--grid", nargs=3, type=int, default=[20, 10, 20], metavar=("X", "Y", "Z"))
    p.add_argument("--gens", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-genome", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("experiments/results/stage2"))
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny CPU check in under 60 seconds")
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


def main(argv: list[str] | None = None) -> int:
    """Run Stage 2 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
    chem = compile_catalog(CATALOG_DIR)
    chem_a, chem_b = stage2_chems(chem)
    brain_cfg = matter_brain_config()
    init_genome = None
    if args.init_genome is not None:
        init_genome, loaded_cfg, _meta = load_genome(args.init_genome)
        brain_cfg = {**brain_cfg, **(loaded_cfg or {})}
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

    random_pre, random_post, _ra = evaluator.episode_worlds(
        RandomAgent(), jnp.zeros((args.eval_seeds, agents), jnp.float32), eval_schedules
    )
    baselines = {}
    for name, agent in (("fixed", FixedForager()), ("adaptive", AdaptiveForager())):
        params = batched_params(agent.default_params(), agents)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.eval_seeds,) + x.shape), params)
        pre, post, _alive = evaluator.episode_worlds(agent, genomes, eval_schedules)
        baselines[f"{name}_pre_food"] = pre
        baselines[f"{name}_post_food"] = post

    out_dir = None if args.no_write else Path(args.out_dir)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl" if out_dir is not None else None

    mutate = growing_mutator(brain_cfg)
    if init_genome is not None:
        genomes = init_population_from_genome(
            init_genome, args.pop, jax.random.PRNGKey(args.seed + 777), mutate, args.mut_std
        )
    else:  # fresh random population
        obs = BrainObs(
            spatial=jnp.zeros((54, 10)),
            scalar=jnp.zeros((16,)),
            aim_features=jnp.zeros((10,)),
            reward_delta=jnp.zeros(()),
            born=jnp.zeros((), jnp.bool_),
        )
        pop_keys = jax.random.split(jax.random.PRNGKey(args.seed), args.pop)
        genomes = jax.jit(lambda ks: jax.vmap(lambda k: brain.init(k, brain.initialize_carry(k, None), obs))(ks))(
            pop_keys
        )

    @jax.jit
    def evolve_step(genomes_, fitness_, key_):
        return evolve_population(genomes_, fitness_, key_, args.elites, args.mut_std, mutate_fn=mutate)

    capacity = jax.jit(lambda g: network_size(g, n_out=N_ACTIONS))
    h_max = int(brain_cfg["GROW_HIDDEN_MAX"])
    best_key = None
    best_gen = None
    best_eval_post = None
    best_eval_pre = None
    best_eval_knockout = None
    best_eval_pre_knockout = None
    last_eval = None

    for gen in range(args.gens):
        train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
        schedules = []
        for s in range(args.seeds):
            seed_val = (args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD
            _pol, shift = draw_shift_schedule(seed_val, args.steps, polarity=s % 2)
            schedules.append((seed_val, train_keys[s], s % 2, shift))
        grouped = jax.tree.map(lambda x: x.reshape((groups, agents) + x.shape[1:]), genomes)
        pre, post, alive = evaluator.episode_grouped(brain, grouped, schedules)
        pre_per = pre.mean(axis=0).reshape(-1)
        post_per = post.mean(axis=0).reshape(-1)
        alive_per = alive.mean(axis=0).reshape(-1)
        fitness = post_per + args.pre_weight * pre_per + args.survival_weight * alive_per
        conns, hidden = capacity(genomes)
        row = {
            "gen": gen,
            "elapsed_s": round(time.perf_counter() - started, 1),
            "pre_food_mean": float(pre_per.mean()),
            "post_food_mean": float(post_per.mean()),
            "post_food_best": float(post_per.max()),
            "fitness_mean": float(fitness.mean()),
            "fitness_best": float(fitness.max()),
            "alive_frac": float((alive_per / args.steps).mean()),
            "hidden_mean": float(np.asarray(hidden).mean()),
            "hidden_max": float(np.asarray(hidden).max()),
            "hidden_near_cap_frac": float((np.asarray(hidden) >= 0.9 * h_max).mean()),
            "synapses_mean": float(np.asarray(conns).mean()),
            "synapses_max": float(np.asarray(conns).max()),
        }
        if gen % args.eval_every == 0 or gen == args.gens - 1:
            best_idx = int(np.argmax(fitness))
            best_single = jax.tree.map(lambda x, i=best_idx: x[i], genomes)
            worlds = _worlds_genomes(best_single, args.eval_seeds, agents)
            ko_worlds = _worlds_genomes(learning_off(best_single), args.eval_seeds, agents)
            (eval_pre, eval_post, _a), (ko_pre, ko_post, _b) = evaluator.episode_worlds_pair(
                brain, worlds, ko_worlds, eval_schedules
            )
            row["eval_post_plastic"] = eval_post
            row["eval_pre_plastic"] = eval_pre
            row["eval_post_knockout"] = ko_post
            row["eval_pre_knockout"] = ko_pre
            last_eval = (eval_pre, eval_post, ko_pre, ko_post)
            key = _checkpoint_key(eval_post)
            if best_key is None or key > best_key:
                best_key = key
                best_gen = gen
                best_eval_post = eval_post
                best_eval_pre = eval_pre
                best_eval_knockout = ko_post
                best_eval_pre_knockout = ko_pre
                if out_dir is not None:
                    save_genome(
                        out_dir / "best_genome.npz",
                        best_single,
                        brain_cfg,
                        {
                            "gen": gen,
                            "eval_post_plastic": eval_post,
                            "eval_post_knockout": ko_post,
                            "random_post_food": random_post,
                            "fixed_post_food": baselines["fixed_post_food"],
                            "adaptive_post_food": baselines["adaptive_post_food"],
                            "seed": args.seed,
                            "init_genome": str(args.init_genome) if args.init_genome else None,
                        },
                    )
        eval_bit = (
            f" eval_post={row['eval_post_plastic']:.2f} eval_ko={row['eval_post_knockout']:.2f}"
            if "eval_post_plastic" in row
            else ""
        )
        print(
            f"gen {gen} t={row['elapsed_s']:.1f}s pre={row['pre_food_mean']:.2f} post={row['post_food_mean']:.2f} "
            f"best={row['post_food_best']:.2f} fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} "
            f"hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} cap={row['hidden_near_cap_frac']:.2f} "
            f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{eval_bit}",
            flush=True,
        )
        if history_path is not None:
            with history_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        if gen < args.gens - 1:
            genomes = evolve_step(
                genomes, jnp.asarray(fitness, jnp.float32), jax.random.PRNGKey(args.seed + 555_000 + gen)
            )

    if last_eval is None or best_eval_post is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    final_pre, final_post, final_ko_pre, final_ko = last_eval
    stage2_pass = _judge_pass(best_eval_post, best_eval_knockout, random_post)
    ratio_ko = (
        best_eval_post / best_eval_knockout if best_eval_knockout > 0 else ("inf" if best_eval_post > 0 else None)
    )
    ratio_rand = best_eval_post / random_post if random_post > 0 else ("inf" if best_eval_post > 0 else None)
    summary = {
        "stage2_pass": stage2_pass,
        "judged_checkpoint": "best",
        "best_gen": int(best_gen),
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
        "random_pre_food": random_pre,
        "random_post_food": random_post,
        "fixed_pre_food": baselines["fixed_pre_food"],
        "fixed_post_food": baselines["fixed_post_food"],
        "adaptive_pre_food": baselines["adaptive_pre_food"],
        "adaptive_post_food": baselines["adaptive_post_food"],
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": agents,
        "gens": args.gens,
        "steps": args.steps,
        "pre_weight": args.pre_weight,
        "survival_weight": args.survival_weight,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    print(
        f"stage2_pass={stage2_pass} best_post={best_eval_post:.3f} best_ko={best_eval_knockout:.3f} "
        f"final_post={final_post:.3f} final_ko={final_ko:.3f} "
        f"random_post={random_post:.3f} fixed_post={baselines['fixed_post_food']:.3f} "
        f"adaptive_post={baselines['adaptive_post_food']:.3f}"
    )
    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
