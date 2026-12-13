"""Stage 1 foraging evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on seeded ecosystem worlds.
Fitness per genome is mean episode food plus a survival term, reduced
over the train seeds. The population splits into consecutive groups
of `--agents-per-world` genomes sharing one world per train seed, so
every genome sees the same seed set, cells, and spawns per seed.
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
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainAction, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, run_steps
from evolutionary_neural_networks.scenarios.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.evolve import evolve_population
from evolutionary_neural_networks.scenarios.genome_io import save_genome, tile_genome
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states

ROOT = Path(__file__).resolve().parents[1]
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


def _grouped(genomes, groups: int, agents: int):
    return jax.tree.map(lambda x: x.reshape((groups, agents) + x.shape[1:]), genomes)


def _single_grouped(single_genome, agents: int, groups: int):
    tiled = tile_genome(single_genome, groups * agents)
    return jax.tree.map(lambda x: x.reshape((groups, agents) + x.shape[1:]), tiled)


def _eval_mean_food(evaluator: _Evaluator, brain, grouped_genomes, seed_keys) -> float:
    """Mean per-agent episode food over seeds and agents for grouped genomes."""
    food, _alive = evaluator.episode(brain, grouped_genomes, seed_keys)
    return float(food.mean())


def _random_population(brain, count: int, seed: int):
    """Return `count` fresh random genomes for `brain` from `seed`."""
    obs = BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.zeros((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), jnp.bool_),
    )
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    make = jax.jit(lambda ks: jax.vmap(lambda k: brain.init(k, brain.initialize_carry(k, None), obs))(ks))
    return make(keys)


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
    p.add_argument("--pop", type=int, default=64)
    p.add_argument("--agents-per-world", type=int, default=8)
    p.add_argument("--elites", type=int, default=8)
    p.add_argument("--mut-std", type=float, default=0.05)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--eval-seeds", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--physics-ticks", type=int, default=4)
    p.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    p.add_argument("--gens", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--survival-weight", type=float, default=0.05)
    p.add_argument("--out-dir", type=Path, default=Path("experiments/results/stage1"))
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny CPU check in under 60 seconds")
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


def main(argv: list[str] | None = None) -> int:
    """Run Stage 1 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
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

    random_brain, random_name, reactive_brain = _baseline_brains()
    random_grouped = jnp.zeros((1, args.agents_per_world), jnp.float32)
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

    out_dir = None if args.no_write else Path(args.out_dir)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl" if out_dir is not None else None

    genomes = _random_population(brain, args.pop, args.seed)
    mutate = growing_mutator(brain_cfg)

    @jax.jit
    def evolve_step(genomes_, fitness_, key_):
        return evolve_population(genomes_, fitness_, key_, args.elites, args.mut_std, mutate_fn=mutate)

    capacity = jax.jit(lambda g: network_size(g, n_out=N_ACTIONS))
    h_max = int(brain_cfg["GROW_HIDDEN_MAX"])
    best_key = None
    best_gen = None
    saved_eval_plastic = saved_eval_knockout = None
    last_eval_plastic = last_eval_knockout = None

    for gen in range(args.gens):
        train_seeds = [(args.seed + gen * args.seeds + s) % TRAIN_SEED_MOD for s in range(args.seeds)]
        train_keys = list(jax.random.split(jax.random.PRNGKey(args.seed + 10_007 * gen), args.seeds))
        train_pairs = list(zip(train_seeds, train_keys, strict=True))
        food, alive = evaluator.episode(brain, _grouped(genomes, groups, args.agents_per_world), train_pairs)
        food_per = food.mean(axis=0).reshape(-1)
        alive_per = alive.mean(axis=0).reshape(-1)
        fitness = food_per + args.survival_weight * alive_per
        conns, hidden = capacity(genomes)
        row = {
            "gen": gen,
            "elapsed_s": round(time.perf_counter() - started, 1),
            "food_mean": float(food_per.mean()),
            "food_best": float(food_per.max()),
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
            plastic_single = _single_grouped(best_single, args.agents_per_world, groups)
            knockout_single = _single_grouped(learning_off(best_single), args.agents_per_world, groups)
            eval_plastic, eval_knockout = evaluator.episode_pair_mean(
                brain, plastic_single, knockout_single, eval_pairs
            )
            row["eval_food_plastic"] = eval_plastic
            row["eval_food_knockout"] = eval_knockout
            last_eval_plastic, last_eval_knockout = eval_plastic, eval_knockout
            key = _checkpoint_key(eval_plastic)
            if best_key is None or key > best_key:
                best_key = key
                best_gen = gen
                saved_eval_plastic, saved_eval_knockout = eval_plastic, eval_knockout
                if out_dir is not None:
                    save_genome(
                        out_dir / "best_genome.npz",
                        best_single,
                        brain_cfg,
                        {
                            "gen": gen,
                            "eval_food_plastic": eval_plastic,
                            "eval_food_knockout": eval_knockout,
                            "random_food": random_food,
                            "seed": args.seed,
                        },
                    )
        print(
            f"gen {gen} elapsed={row['elapsed_s']:.1f}s food_mean={row['food_mean']:.3f} "
            f"food_best={row['food_best']:.3f} fitness_mean={row['fitness_mean']:.3f} "
            f"alive_frac={row['alive_frac']:.3f} hidden_mean={row['hidden_mean']:.1f} "
            f"hidden_max={row['hidden_max']:.0f} near_cap={row['hidden_near_cap_frac']:.2f} "
            f"syn_mean={row['synapses_mean']:.1f} syn_max={row['synapses_max']:.0f}"
            + (
                f" eval_plastic={row['eval_food_plastic']:.3f} eval_knockout={row['eval_food_knockout']:.3f}"
                if "eval_food_plastic" in row
                else ""
            ),
            flush=True,
        )
        if history_path is not None:
            with history_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        if gen < args.gens - 1:
            genomes = evolve_step(
                genomes, jnp.asarray(fitness, jnp.float32), jax.random.PRNGKey(args.seed + 555_000 + gen)
            )

    if last_eval_plastic is None or saved_eval_plastic is None:  # unreachable: final gen always evaluates
        raise RuntimeError("no evaluation ran")
    ratio = saved_eval_plastic / random_food if random_food > 0 else float("inf")
    stage1_pass = _judge_pass(saved_eval_plastic, saved_eval_knockout, random_food)
    summary = {
        "stage1_pass": stage1_pass,
        "judged_checkpoint": "best",
        "best_gen": int(best_gen),
        "eval_food_plastic": saved_eval_plastic,
        "eval_food_knockout": saved_eval_knockout,
        "best_eval_food_plastic": saved_eval_plastic,
        "best_eval_food_knockout": saved_eval_knockout,
        "final_eval_food_plastic": last_eval_plastic,
        "final_eval_food_knockout": last_eval_knockout,
        "random_food": random_food,
        "random_baseline": random_name,
        "reactive_food": reactive_food,
        "ratio_vs_random": ratio if np.isfinite(ratio) else "inf",
        "knockout_ratio": saved_eval_knockout / saved_eval_plastic if saved_eval_plastic > 0 else None,
        "seed": args.seed,
        "pop": args.pop,
        "agents_per_world": args.agents_per_world,
        "gens": args.gens,
        "steps": args.steps,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    print(
        f"stage1_pass={stage1_pass} eval_plastic={saved_eval_plastic:.3f} "
        f"eval_knockout={saved_eval_knockout:.3f} random={random_food:.3f} "
        f"ratio_vs_random={summary['ratio_vs_random']}"
    )
    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
