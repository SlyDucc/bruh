"""Stage 4 building evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on solo rotated dam worlds. Fitness is food plus a tiny survival
tie-breaker; held-out eval compares placing allowed, placing denied, and plasticity off. No material shaping.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder, RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.evolve import evolve_population
from evolutionary_neural_networks.scenarios.genome_io import load_genome, save_genome, tile_genome
from evolutionary_neural_networks.scenarios.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.stage_common import (
    build_batched_states,
    capacity_metrics,
    grouped,
    init_population_from_genome,
    random_population,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
EVAL_SEED_BASE, SEED_MOD = 40_000, 10_000
FLAG_NAMES = ("placed", "dam_standing", "water_retained", "building_verified")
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 4 evolution command line."""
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
    p.add_argument("--inventory-size", type=int, default=4)
    p.add_argument("--breach-width", type=int, choices=(1, 2), default=2)
    p.add_argument("--bricks", type=int, default=4)
    p.add_argument("--mix-fresh-frac", type=float, default=0.0)
    p.add_argument("--grid", nargs=3, type=int, default=[16, 10, 16], metavar=("X", "Y", "Z"))
    p.add_argument("--gens", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init-genome", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("experiments/results/stage4"))
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny CPU check in under 60 seconds")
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


def _ratio(numerator: float, denominator: float) -> float:
    """Return the causal ratio, infinite when only the numerator is positive."""
    if denominator > 0:
        return numerator / denominator
    return float("inf") if numerator > 0 else 0.0


def _judge_pass(ev: dict, no_place: dict, ko: dict) -> bool:
    """Stage 4 pass bar, judged on the best checkpoint metrics."""
    return bool(
        ev["food"] > 0
        and (_ratio(ev["food"], no_place["food"]) >= 1.5 or _ratio(ev["alive_steps"], no_place["alive_steps"]) >= 1.5)
        and ev["food"] > ko["food"]
        and ev["building_verified"] >= 0.5
    )


def _checkpoint_key(ev: dict, no_place: dict, ko: dict) -> tuple[bool, bool, float]:
    """Selection key for the saved best checkpoint; higher wins, ties keep the earlier checkpoint."""
    return (_judge_pass(ev, no_place, ko), bool(ev["building_verified"] >= 0.5), float(ev["food"]))


def main(argv: list[str] | None = None) -> int:
    """Run Stage 4 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
    chem = compile_catalog(CATALOG_DIR)
    brain_cfg = matter_brain_config()
    init_genome = None
    if args.init_genome is not None:
        init_genome, loaded_cfg, _meta = load_genome(args.init_genome)
        brain_cfg = {**brain_cfg, **(loaded_cfg or {})}
    brain = GrowingBrain(brain_cfg)
    grid = Config(args.grid[0], args.grid[1], args.grid[2])
    evaluator = _Evaluator(
        chem, grid, args.inventory_size, args.steps, args.physics_ticks, args.breach_width, args.bricks
    )
    groups = args.pop // args.agents_per_world
    agents = args.agents_per_world

    eval_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 999_983), args.eval_seeds))
    eval_schedules = [(EVAL_SEED_BASE + i, i % 4, eval_keys[i]) for i in range(args.eval_seeds)]

    baselines = {}
    if args.smoke:  # scripted rollout compiles dominate CPU smoke time; the real run evaluates baselines
        for name in ("random", "dam_builder", "dam_builder_no_place"):
            baselines[f"{name}_food"] = 0.0
            baselines[f"{name}_verified_frac"] = 0.0
    else:
        random_out = evaluator.episode_worlds(
            RandomAgent(), jnp.zeros((args.eval_seeds, agents), jnp.float32), eval_schedules
        )
        baselines["random_food"] = random_out["food"]
        baselines["random_verified_frac"] = random_out["building_verified"]
        dam_builder = DamBuilder()
        dam_params = batched_params(dam_builder.default_params(), agents)
        dam_genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.eval_seeds,) + x.shape), dam_params)
        dam_on = evaluator.episode_worlds(dam_builder, dam_genomes, eval_schedules, allow_place=True)
        dam_off = evaluator.episode_worlds(dam_builder, dam_genomes, eval_schedules, allow_place=False)
        baselines.update(
            dam_builder_food=dam_on["food"],
            dam_builder_verified_frac=dam_on["building_verified"],
            dam_builder_no_place_food=dam_off["food"],
            dam_builder_no_place_verified_frac=dam_off["building_verified"],
        )

    out_dir = None if args.no_write else Path(args.out_dir)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl" if out_dir is not None else None

    mutate = growing_mutator(brain_cfg)
    n_fresh = int(args.pop * args.mix_fresh_frac) if init_genome is not None else 0
    if init_genome is not None and n_fresh < args.pop:
        warm = init_population_from_genome(
            init_genome, args.pop - n_fresh, jax.random.PRNGKey(args.seed + 777), mutate, args.mut_std
        )
    else:
        warm = None
    if init_genome is None or n_fresh:
        fresh_count = n_fresh if init_genome is not None else args.pop
        fresh_seed = args.seed + 4242 if init_genome is not None else args.seed
        fresh = random_population(brain, fresh_count, fresh_seed)
        genomes = fresh if warm is None else jax.tree.map(lambda w, f: jnp.concatenate([w, f], axis=0), warm, fresh)
    else:
        genomes = warm

    @jax.jit
    def evolve_step(genomes_, fitness_, key_):
        return evolve_population(genomes_, fitness_, key_, args.elites, args.mut_std, mutate_fn=mutate)

    h_max = int(brain_cfg["GROW_HIDDEN_MAX"])
    best_key = None
    best_gen = None
    best_eval = None
    last_eval = None

    for gen in range(args.gens):
        train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
        schedules = [((args.seed + gen * args.seeds + s) % SEED_MOD, s % 4, train_keys[s]) for s in range(args.seeds)]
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
            "train_placed_mean": float(flag_means[0]),
            "train_dam_standing_frac": float(flag_means[1]),
            "train_water_retained_frac": float(flag_means[2]),
            "train_building_verified_frac": float(flag_means[3]),
            **capacity_metrics(genomes, h_max),
        }
        if gen % args.eval_every == 0 or gen == args.gens - 1:
            best_idx = int(np.argmax(fitness))
            best_single = jax.tree.map(lambda x, i=best_idx: x[i], genomes)
            tiled = tile_genome(best_single, args.eval_seeds * agents)
            worlds = jax.tree.map(lambda x: x.reshape((args.eval_seeds, agents) + x.shape[1:]), tiled)
            no_place = evaluator.episode_worlds(brain, worlds, eval_schedules, allow_place=False)
            ko_tiled = tile_genome(learning_off(best_single), args.eval_seeds * agents)
            ko_worlds = jax.tree.map(lambda x: x.reshape((args.eval_seeds, agents) + x.shape[1:]), ko_tiled)
            ev, ko = evaluator.episode_worlds_pair(brain, worlds, ko_worlds, eval_schedules)
            row["eval_food_plastic"] = ev["food"]
            row["eval_alive_plastic"] = ev["alive_steps"]
            row["eval_placed_mean"] = ev["placed"]
            row["eval_dam_standing_frac"] = ev["dam_standing"]
            row["eval_water_retained_frac"] = ev["water_retained"]
            row["eval_building_verified_frac"] = ev["building_verified"]
            row["eval_food_no_place"] = no_place["food"]
            row["eval_alive_no_place"] = no_place["alive_steps"]
            row["eval_no_place_verified_frac"] = no_place["building_verified"]
            row["eval_food_knockout"] = ko["food"]
            row["eval_knockout_verified_frac"] = ko["building_verified"]
            last_eval = (ev, no_place, ko)
            key = _checkpoint_key(ev, no_place, ko)
            if best_key is None or key > best_key:
                best_key = key
                best_gen = gen
                best_eval = (ev, no_place, ko)
                if out_dir is not None:
                    meta = {
                        "gen": gen,
                        "eval_food_plastic": ev["food"],
                        "eval_building_verified_frac": ev["building_verified"],
                        "eval_food_no_place": no_place["food"],
                        "eval_food_knockout": ko["food"],
                        "seed": args.seed,
                    }
                    save_genome(out_dir / "best_genome.npz", best_single, brain_cfg, meta)
        eval_bit = (
            f" eval={row['eval_food_plastic']:.2f}/{row['eval_building_verified_frac']:.2f}"
            f"/{row['eval_food_no_place']:.2f}/{row['eval_food_knockout']:.2f}"
            if "eval_food_plastic" in row
            else ""
        )
        print(
            f"gen {gen} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
            f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} placed={row['train_placed_mean']:.2f} "
            f"dam={row['train_dam_standing_frac']:.2f} water={row['train_water_retained_frac']:.2f} "
            f"verified={row['train_building_verified_frac']:.2f} hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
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
    final_ev, final_no_place, final_ko = last_eval
    best_ev, best_no_place, best_ko = best_eval if best_eval is not None else last_eval
    food_ratio = _ratio(best_ev["food"], best_no_place["food"])
    alive_ratio = _ratio(best_ev["alive_steps"], best_no_place["alive_steps"])
    stage4_pass = _judge_pass(best_ev, best_no_place, best_ko)
    summary = {
        "stage4_pass": stage4_pass,
        "judged_checkpoint": "best",
        "best_gen": int(best_gen) if best_gen is not None else None,
        "final_eval_food_plastic": final_ev["food"],
        "final_eval_alive_plastic": final_ev["alive_steps"],
        "final_eval_placed_mean": final_ev["placed"],
        "final_eval_dam_standing_frac": final_ev["dam_standing"],
        "final_eval_water_retained_frac": final_ev["water_retained"],
        "final_eval_building_verified_frac": final_ev["building_verified"],
        "final_eval_food_no_place": final_no_place["food"],
        "final_eval_alive_no_place": final_no_place["alive_steps"],
        "final_eval_no_place_verified_frac": final_no_place["building_verified"],
        "final_eval_food_knockout": final_ko["food"],
        "final_eval_knockout_verified_frac": final_ko["building_verified"],
        "best_eval_food_plastic": best_ev["food"],
        "best_eval_alive_plastic": best_ev["alive_steps"],
        "best_eval_placed_mean": best_ev["placed"],
        "best_eval_dam_standing_frac": best_ev["dam_standing"],
        "best_eval_water_retained_frac": best_ev["water_retained"],
        "best_eval_building_verified_frac": best_ev["building_verified"],
        "best_eval_food_no_place": best_no_place["food"],
        "best_eval_alive_no_place": best_no_place["alive_steps"],
        "best_eval_no_place_verified_frac": best_no_place["building_verified"],
        "best_eval_food_knockout": best_ko["food"],
        "best_eval_knockout_verified_frac": best_ko["building_verified"],
        "food_ratio_vs_no_place": food_ratio,
        "alive_ratio_vs_no_place": alive_ratio,
        **baselines,
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": agents,
        "inventory_size": args.inventory_size,
        "breach_width": args.breach_width,
        "bricks": args.bricks,
        "mix_fresh_frac": args.mix_fresh_frac,
        "gens": args.gens,
        "steps": args.steps,
        "survival_weight": args.survival_weight,
        "init_genome": str(args.init_genome) if args.init_genome else None,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    print(
        f"stage4_pass={stage4_pass} best_food={best_ev['food']:.3f} best_no_place={best_no_place['food']:.3f} "
        f"best_ko={best_ko['food']:.3f} best_verified={best_ev['building_verified']:.3f} "
        f"final_food={final_ev['food']:.3f} food_ratio={food_ratio:.3f} "
        f"alive_ratio={alive_ratio:.3f} dam_builder={baselines['dam_builder_food']:.3f} "
        f"random={baselines['random_food']:.3f}"
    )
    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
