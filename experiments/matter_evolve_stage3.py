"""Stage 3 tool/terrain-use evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on solo rotated depth-task worlds. Fitness is food plus a tiny survival
tie-breaker over balanced-orientation train seeds; no material-named shaping. Held-out eval verifies the causal
chain (dug berm, flooded terrace, irrigated growth) on every seed.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.es.search import mutator
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import ChainAgent, RandomAgent, ReactiveForager, WaitNearWater
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.evolve import evolve_population
from evolutionary_neural_networks.scenarios.genome_io import load_genome, save_genome, tile_genome
from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.stage3 import build_stage3_cells, make_stage3_rollout
from evolutionary_neural_networks.scenarios.stage_common import (
    capacity_metrics,
    grouped,
    init_population_from_genome,
    random_population,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EVAL_SEED_BASE, TRAIN_SEED_MOD = 30_000, 10_000
FLAG_NAMES = ("berm_dug", "water_in_terrace", "irrigated_growth", "seed_placed", "plant_sprouted", "chain_verified")


class _Evaluator:
    def __init__(self, chem, world_cfg: WorldConfig, steps: int):
        self._chem = chem
        self._cfg = world_cfg
        self._steps = int(steps)
        self._rollouts: dict[int, object] = {}
        self._builders: dict[tuple[int, int], object] = {}

    def _rollout(self, brain):
        if id(brain) not in self._rollouts:
            self._rollouts[id(brain)] = make_stage3_rollout(self._chem, brain, self._cfg, self._steps)
        return self._rollouts[id(brain)]

    def _builder(self, brain, groups: int):
        cache_key = (id(brain), groups)
        if cache_key not in self._builders:
            chem, cfg, agents = self._chem, self._cfg, int(self._cfg.max_agents)

            @partial(jax.jit, static_argnames=("spawn",))
            def build(cells_, spawn, key_):
                base = init_world(cfg, chem, brain, key_, spawn_pos=np.asarray(spawn), cells=cells_)
                if groups == 1:
                    return jax.tree.map(lambda x: jnp.broadcast_to(x, (1,) + x.shape), base)
                key_a, key_b = jax.random.split(key_)
                carry_keys = jax.random.split(key_a, groups * agents).reshape(groups, agents, 2)
                carries = jax.vmap(lambda kk: jax.vmap(lambda k: brain.initialize_carry(k, None))(kk))(carry_keys)
                states = jax.tree.map(lambda x: jnp.broadcast_to(x, (groups,) + x.shape), base)
                return states.replace(brain_carry=carries, key=jax.random.split(key_b, groups))

            self._builders[cache_key] = build
        return self._builders[cache_key]

    def _seed_world(self, seed: int, side: int, brain, groups: int, key):
        cells, spawn, meta = build_stage3_cells(self._cfg.grid, self._chem, int(seed), int(side))
        states = self._builder(brain, groups)(cells, tuple(map(tuple, spawn.tolist())), key)
        shape = meta["berm_mask"].shape
        berm = jnp.broadcast_to(jnp.asarray(meta["berm_mask"]), (groups,) + shape)
        terrace = jnp.broadcast_to(jnp.asarray(meta["terrace_mask"]), (groups,) + shape)
        return states, berm, terrace

    def episode_grouped(self, brain, grouped_genomes, schedules):
        groups = int(jax.tree.leaves(grouped_genomes)[0].shape[0])
        foods, alives, flag_rows = [], [], []
        for seed, side, key in schedules:
            states, berm, terrace = self._seed_world(seed, side, brain, groups, key)
            out = self._rollout(brain)(states, grouped_genomes, berm, terrace)
            foods.append(np.asarray(out[0], dtype=np.float32))
            alives.append(np.asarray(out[1], dtype=np.float32))
            flag_rows.append(np.stack([np.asarray(f, dtype=np.float32) for f in out[2:]], axis=-1))
        return np.stack(foods), np.stack(alives), np.stack(flag_rows)

    def episode_worlds(self, brain, world_genomes, schedules) -> dict:
        states_list, berm_list, terrace_list = [], [], []
        for seed, side, key in schedules:
            states, berm, terrace = self._seed_world(seed, side, brain, 1, key)
            states_list.append(jax.tree.map(lambda x: x[0], states))
            berm_list.append(berm[0])
            terrace_list.append(terrace[0])
        states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
        out = self._rollout(brain)(states, world_genomes, jnp.stack(berm_list), jnp.stack(terrace_list))
        result = {"food": float(np.asarray(out[0]).mean()), "alive_steps": float(np.asarray(out[1]).mean())}
        for name, flags in zip(FLAG_NAMES, out[2:], strict=True):
            result[name] = float(np.asarray(flags, dtype=np.float32).mean())
        return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 3 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pop", type=int, default=64)
    p.add_argument("--agents-per-world", type=int, default=1)
    p.add_argument("--elites", type=int, default=8)
    p.add_argument("--mut-std", type=float, default=0.05)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--eval-seeds", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--survival-weight", type=float, default=0.005)
    p.add_argument("--physics-ticks", type=int, default=4)
    p.add_argument("--grid", nargs=3, type=int, default=[16, 10, 16], metavar=("X", "Y", "Z"))
    p.add_argument("--gens", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-genome", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("experiments/results/stage3"))
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny CPU check in under 60 seconds")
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


def main(argv: list[str] | None = None) -> int:
    """Run Stage 3 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
    chem = compile_catalog(CATALOG_DIR)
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
    evaluator = _Evaluator(chem, world_cfg, args.steps)
    groups = args.pop // args.agents_per_world
    agents = args.agents_per_world

    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_schedules = [(EVAL_SEED_BASE + i, i % 4, eval_keys[i]) for i in range(args.eval_seeds)]

    baselines = {}
    if args.smoke:  # scripted rollout compiles cost 25-44 s each on CPU; the real run evaluates baselines
        for name in ("random", "reactive", "wait", "chain_agent"):
            baselines[f"{name}_food"] = 0.0
            baselines[f"{name}_chain_frac"] = 0.0
    else:
        random_out = evaluator.episode_worlds(
            RandomAgent(), jnp.zeros((args.eval_seeds, agents), jnp.float32), eval_schedules
        )
        baselines.update(random_food=random_out["food"], random_chain_frac=random_out["chain_verified"])
        for name, agent in (("reactive", ReactiveForager()), ("wait", WaitNearWater()), ("chain_agent", ChainAgent())):
            params = batched_params(agent.default_params(), agents)
            genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.eval_seeds,) + x.shape), params)
            out = evaluator.episode_worlds(agent, genomes, eval_schedules)
            baselines.update({f"{name}_food": out["food"], f"{name}_chain_frac": out["chain_verified"]})

    out_dir = None if args.no_write else Path(args.out_dir)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl" if out_dir is not None else None

    mutate = mutator("growing", brain_cfg)
    if init_genome is not None:
        genomes = init_population_from_genome(
            init_genome, args.pop, jax.random.PRNGKey(args.seed + 777), mutate, args.mut_std
        )
    else:
        genomes = random_population(brain, args.pop, args.seed)

    @jax.jit
    def evolve_step(genomes_, fitness_, key_):
        return evolve_population(genomes_, fitness_, key_, args.elites, args.mut_std, mutate_fn=mutate)

    h_max = int(brain_cfg["GROW_HIDDEN_MAX"])
    best_eval_food = float("-inf")
    best_eval_chain = None
    best_eval_knockout = None
    last_eval = None

    for gen in range(args.gens):
        train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
        schedules = [
            ((args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD, s % 4, train_keys[s]) for s in range(args.seeds)
        ]
        food, alive, flags = evaluator.episode_grouped(brain, grouped(genomes, groups, agents), schedules)
        food_per = food.mean(axis=0).reshape(-1)
        alive_per = alive.mean(axis=0).reshape(-1)
        fitness = food_per + args.survival_weight * alive_per
        flag_means = flags.mean(axis=(0, 1))
        row = {
            "gen": gen,
            "elapsed_s": round(time.perf_counter() - started, 1),
            "food_mean": float(food_per.mean()),
            "food_best": float(food_per.max()),
            "fitness_mean": float(fitness.mean()),
            "alive_frac": float((alive_per / args.steps).mean()),
            "train_berm_dug_frac": float(flag_means[0]),
            "train_water_frac": float(flag_means[1]),
            "train_chain_frac": float(flag_means[5]),
            **capacity_metrics(genomes, h_max),
        }
        if gen % args.eval_every == 0 or gen == args.gens - 1:
            best_idx = int(np.argmax(fitness))
            best_single = jax.tree.map(lambda x, i=best_idx: x[i], genomes)
            tiled = tile_genome(best_single, args.eval_seeds * agents)
            worlds = jax.tree.map(lambda x: x.reshape((args.eval_seeds, agents) + x.shape[1:]), tiled)
            ev = evaluator.episode_worlds(brain, worlds, eval_schedules)
            ko_tiled = tile_genome(learning_off(best_single), args.eval_seeds * agents)
            ko_worlds = jax.tree.map(lambda x: x.reshape((args.eval_seeds, agents) + x.shape[1:]), ko_tiled)
            ko = evaluator.episode_worlds(brain, ko_worlds, eval_schedules)
            row["eval_food_plastic"] = ev["food"]
            row["eval_chain_frac"] = ev["chain_verified"]
            row["eval_berm_dug_frac"] = ev["berm_dug"]
            row["eval_water_frac"] = ev["water_in_terrace"]
            row["eval_growth_frac"] = ev["irrigated_growth"]
            row["eval_food_knockout"] = ko["food"]
            row["eval_knockout_chain_frac"] = ko["chain_verified"]
            last_eval = (ev, ko)
            if ev["food"] > best_eval_food:
                best_eval_food = ev["food"]
                best_eval_chain = ev["chain_verified"]
                best_eval_knockout = ko["food"]
                if out_dir is not None:
                    meta = {
                        "gen": gen,
                        "eval_food_plastic": ev["food"],
                        "eval_chain_frac": ev["chain_verified"],
                        "eval_food_knockout": ko["food"],
                        "seed": args.seed,
                    }
                    save_genome(out_dir / "best_genome.npz", best_single, brain_cfg, meta)
        eval_bit = (
            f" eval={row['eval_food_plastic']:.2f}/{row['eval_chain_frac']:.2f}/{row['eval_food_knockout']:.2f}"
            if "eval_food_plastic" in row
            else ""
        )
        print(
            f"gen {gen} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
            f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} berm={row['train_berm_dug_frac']:.2f} "
            f"water={row['train_water_frac']:.2f} chain={row['train_chain_frac']:.2f} "
            f"hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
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

    if last_eval is None:
        raise RuntimeError("no evaluation ran")
    final_ev, final_ko = last_eval
    reactive_food = baselines["reactive_food"]
    wait_food = baselines["wait_food"]
    stage3_pass = bool(
        final_ev["food"] > 0
        and final_ev["food"] >= 1.3 * reactive_food
        and final_ev["food"] >= 1.3 * wait_food
        and final_ev["food"] > final_ko["food"]
        and final_ev["chain_verified"] >= 0.5
    )
    summary = {
        "stage3_pass": stage3_pass,
        "final_eval_food_plastic": final_ev["food"],
        "final_eval_food_knockout": final_ko["food"],
        "final_eval_chain_frac": final_ev["chain_verified"],
        "final_eval_knockout_chain_frac": final_ko["chain_verified"],
        "final_berm_dug_frac": final_ev["berm_dug"],
        "final_water_frac": final_ev["water_in_terrace"],
        "final_growth_frac": final_ev["irrigated_growth"],
        "final_seed_placed_frac": final_ev["seed_placed"],
        "final_sprouted_frac": final_ev["plant_sprouted"],
        "best_eval_food_plastic": best_eval_food,
        "best_eval_chain_frac": best_eval_chain,
        "best_eval_food_knockout": best_eval_knockout,
        "ratio_vs_reactive": final_ev["food"] / reactive_food if reactive_food > 0 else None,
        "ratio_vs_wait": final_ev["food"] / wait_food if wait_food > 0 else None,
        **baselines,
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": agents,
        "gens": args.gens,
        "steps": args.steps,
        "survival_weight": args.survival_weight,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    print(
        f"stage3_pass={stage3_pass} final_food={final_ev['food']:.3f} final_ko={final_ko['food']:.3f} "
        f"chain={final_ev['chain_verified']:.3f} reactive={reactive_food:.3f} wait={wait_food:.3f} "
        f"random={baselines['random_food']:.3f} chain_agent={baselines['chain_agent_food']:.3f}"
    )
    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
