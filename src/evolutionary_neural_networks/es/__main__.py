"""Evolve genomes by direct selection in an arena benchmark (es/search.py).

    python -m evolutionary_neural_networks.es --genomes runs/best-mem-mut01-s2-1M/genomes.npz --generations 300
    python -m evolutionary_neural_networks.es --snapshot runs/X/snapshots/step01000000.pkl
    python -m evolutionary_neural_networks.es                       # fresh Hebbian genomes in the food world

Each generation scores every genome alone in the arena on --seeds new training seeds, keeps the --elites best,
and fills the population with their mutated children. Every --bench-every generations, the --bench-top best
genomes get validation scores on held-out validation seeds, and the elites go to <out>/genomes.npz (read it with
snapshot.load_genomes, or start a new search from it). At the end of the search, the final --bench-top genomes
are scored once on the benchmark seeds 0..bench_seeds-1. <out>/log.jsonl has one row for each generation.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--genomes", default=None, help="start from a genome file (.npz) from the benchmark or a search")
    src.add_argument("--snapshot", default=None, help="start from the living agents of a population snapshot (.pkl)")
    p.add_argument("--brain", default="hebbian", help="the brain type to evolve")
    p.add_argument(
        "--benchmark",
        default="food-v1",
        help="arena or comma-separated list for mixed training (food/patch/water/cue/cue-mild/cue-rand/flip)",
    )
    p.add_argument(
        "--held-out",
        default=None,
        help="optional extra held-out arena scored once at the end on seeds 0..bench_seeds-1",
    )
    p.add_argument("--population", type=int, default=256, help="genomes in each generation")
    p.add_argument("--elites", type=int, default=32, help="best genomes kept unchanged as the parents")
    p.add_argument("--seeds", type=int, default=8, help="training seeds for each genome in each generation")
    p.add_argument(
        "--race-seeds",
        default=None,
        help="two-stage seed racing 'S1,S2' (for example '4,16'): score every genome on S1 seeds, "
        "keep the top 64, then rescore them on S2 seeds and select elites from those scores; "
        "default off (also 'off'); stage seeds come from the training seed stream",
    )
    p.add_argument(
        "--selection",
        choices=("mean_share", "lexicase"),
        default="mean_share",
        help="multi-benchmark elite selection: mean_share (default, mean food_share across benchmarks) or "
        "lexicase (epsilon-lexicase over per-(benchmark, seed) case shares; needs more than one benchmark)",
    )
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--mut-std", type=float, default=None, help="mutation size (default: the source MUTATION_STD)")
    p.add_argument("--steps", type=int, default=400, help="steps in each arena")
    p.add_argument("--batch", type=int, default=2048, help="arenas run in parallel")
    p.add_argument("--bench-every", type=int, default=10, help="score the best genomes on validation seeds this often")
    p.add_argument("--bench-seeds", type=int, default=32, help="validation seeds and final benchmark seeds")
    p.add_argument("--bench-top", type=int, default=8, help="best genomes (by fitness) scored on val/benchmark seeds")
    p.add_argument("--seed", type=int, default=0, help="random seed for selection, mutation, and training arenas")
    p.add_argument("--out", default=None, help="run directory (default: runs/es-<time>)")
    p.add_argument("--grow-hidden-max", type=int, default=None, help="growing brain: max hidden neuron slots")
    p.add_argument("--grow-init-conns", type=int, default=None, help="growing brain: initial active connections")
    p.add_argument("--grow-cost-synapse", type=float, default=None, help="growing brain: energy cost per synapse/step")
    p.add_argument("--grow-cost-neuron", type=float, default=None, help="growing brain: energy cost per hidden/step")
    p.add_argument(
        "--grow-cost-hormone", type=float, default=None, help="growing brain: energy cost per active hormone weight"
    )
    p.add_argument("--mut-add-conn", type=float, default=None, help="growing brain: add-connection rate per child")
    p.add_argument("--mut-del-conn", type=float, default=None, help="growing brain: delete-connection rate per child")
    p.add_argument("--mut-add-neuron", type=float, default=None, help="growing brain: add-neuron split rate per child")
    p.add_argument("--mut-del-neuron", type=float, default=None, help="growing brain: delete-neuron rate per child")
    p.add_argument(
        "--grow-crop-vision",
        action="store_true",
        default=False,
        help="growing brain: when VISION_RANGE > 0, crop grid inputs to the active (2R+1)^2 patch",
    )
    p.add_argument(
        "--grow-hormones",
        type=int,
        default=None,
        help="growing brain: number of unlabeled evolved slow hormone channels (ADR 0006, 0 = off)",
    )
    p.add_argument(
        "--grow-hormones-phasic",
        action="store_true",
        default=False,
        help="growing brain: expose phasic surprise (release - tonic) hormone receptors alongside tonic channels",
    )
    p.add_argument(
        "--grow-stdp",
        action="store_true",
        default=False,
        help="growing brain: add evolved local differential Hebbian / STDP (post_t - post_{t-1}) * pre_j trace term",
    )
    p.add_argument(
        "--grow-no-lifetime-rigl",
        action="store_true",
        default=False,
        help="growing brain: no synapse sprouting or pruning during life (wiring fixed at birth, about 2x faster)",
    )
    p.add_argument(
        "--grow-synapse-levels",
        type=int,
        default=None,
        help="growing brain: K > 0 makes each weight a whole level in [-K, K] times a per-neuron unit (needs "
        "--grow-no-lifetime-rigl or --grow-synapse-slots)",
    )
    p.add_argument(
        "--grow-synapse-slots",
        type=int,
        default=None,
        help="growing brain: S > 0 keeps up to S synapses in a list instead of the full matrix (needs "
        "--grow-synapse-levels)",
    )
    p.add_argument(
        "--grow-candidates",
        type=int,
        default=None,
        help="growing brain: candidate connections a synapse-list brain scores at a time for lifetime growth",
    )
    p.add_argument(
        "--grow-retina",
        action="store_true",
        default=False,
        help="growing brain: enable 4-weight evolved translation-invariant plastic retinal filter across grid cells",
    )
    p.add_argument(
        "--grow-predictive",
        action="store_true",
        default=False,
        help="growing brain: enable ADR 0004 local predictive coding (P/Q loop alignment + homeostasis)",
    )
    p.add_argument(
        "--speciate-reserve",
        type=int,
        default=None,
        help="growing brain: elite slots reserved for novel structure (default: 4 for growing, 0 otherwise)",
    )
    p.add_argument(
        "--archive-mode",
        choices=("size", "behavior"),
        default="size",
        help="elite reserve: 'size' (default) structural size bins for growing; 'behavior' reserves 8 of "
        "32 elite slots for representatives of behavior cells over (move_rate, action_rate, plast_delta) "
        "measured in the rollout (replaces the size reserve; in-life plasticity stays on)",
    )
    p.add_argument(
        "--group-mode",
        choices=("clonal", "mixed"),
        default="clonal",
        help="multi-agent arena mode: clonal (Stage A, r=1, mean group food) or mixed (Stage B, r=0, individual food)",
    )
    p.add_argument(
        "--crossover-rate",
        type=float,
        default=0.0,
        help="fraction of children produced via sexual crossover between two elites before mutation (0 = asexual)",
    )
    p.add_argument(
        "--crossover-overlap",
        type=float,
        default=0.3,
        help="growing brain: minimum Jaccard connection-mask overlap for sexual crossover (else asexual fallback)",
    )
    p.add_argument(
        "--death-penalty",
        type=float,
        default=None,
        help="world rule: energy penalty on every surviving agent per peer death (triggers negative M(t) shock; 0 off)",
    )
    p.add_argument(
        "--death-fitness-penalty",
        type=float,
        default=0.0,
        help="ES fitness penalty * group survival shortfall (1 - steps_alive / steps) to reward keeping all alive",
    )
    p.add_argument(
        "--max-energy",
        type=float,
        default=None,
        help="world rule: maximum agent energy cap (0 uncapped; >= reproduce_threshold when set)",
    )
    p.add_argument(
        "--allow-carry",
        action="store_true",
        default=False,
        help="world rule: enable 1 per-agent item storage slot (pickup/drop via push logit)",
    )
    p.add_argument(
        "--carry-capacity",
        type=float,
        default=None,
        help="with --allow-carry: max food energy held in one storage slot (default 32)",
    )
    p.add_argument(
        "--carry-move-cost",
        type=float,
        default=None,
        help="with --allow-carry: extra movement energy cost per axis while carrying an item (default 0.1)",
    )
    p.add_argument(
        "--reproduce-threshold",
        type=float,
        default=None,
        help="world rule: minimum energy to reproduce in open-world rollouts",
    )
    p.add_argument(
        "--reproduce-cost",
        type=float,
        default=None,
        help="world rule: energy paid by parent on reproduction in open-world rollouts",
    )
    p.add_argument(
        "--scout-vision-range",
        type=int,
        default=None,
        help="world rule: wider vision radius in cells for slot 0 scout while peers use VISION_RANGE (0 off)",
    )
    p.add_argument(
        "--asym-cue-polarity",
        action="store_true",
        default=False,
        help="world rule: give slot 0 private polarity sensing (+1/-1) while peers see 0 (information asymmetry)",
    )
    return p.parse_args(argv)


def initial_population(args, search, rng):
    """(params with --population rows, source description). Source genomes come first, unchanged."""
    import jax
    import jax.numpy as jnp

    from evolutionary_neural_networks.es.search import rows, take

    if args.genomes or args.snapshot:
        params = source_params(args)
        m = rows(params)
        idx = jnp.arange(args.population) % m
        start = take(params, idx)
        noise = jax.vmap(search.mutate_fn, in_axes=(0, 0, None))(
            jax.random.split(rng, args.population), start, args.mut_std
        )
        keep = jnp.arange(args.population) < m
        pop = jax.tree.map(lambda a, b: jnp.where(keep.reshape(-1, *[1] * (a.ndim - 1)), a, b), start, noise)
        return pop, {"genomes" if args.genomes else "snapshot": args.genomes or args.snapshot, "count": int(m)}
    return search.fresh(rng, args.population), {"fresh": args.brain}


def resume_state(args) -> tuple[int, int]:
    """(first_generation, first_train_seed) for a new or continued search.

    Uses `meta["next_train_seed"]` when continuing a search so changing `--seeds` never reuses training seeds,
    and takes at least `train_seed_start(args.seed)` so branching with a new `--seed` gets a disjoint block.
    """
    from evolutionary_neural_networks.es.search import train_seed_start

    base = train_seed_start(args.seed)
    if not args.genomes:
        return 0, base
    from evolutionary_neural_networks import snapshot

    meta = snapshot.load_genomes(args.genomes)["meta"]
    if "search" not in meta or "generation" not in meta:
        return 0, base
    gen = int(meta["generation"]) + 1
    if "next_train_seed" in meta:
        return gen, max(base, int(meta["next_train_seed"]))
    return gen, base + gen * args.seeds  # genome files from before next_train_seed was saved


def first_generation(args) -> int:
    """0, or after the last generation of the search that wrote --genomes, so a continued search uses new seeds."""
    return resume_state(args)[0]


def source_config(args) -> dict:
    from evolutionary_neural_networks import snapshot

    if args.genomes:
        return snapshot.load_genomes(args.genomes)["config"]
    if args.snapshot:
        return snapshot.load(args.snapshot)["config"]
    from evolutionary_neural_networks.world.config import food_world_config

    return food_world_config(num_agents=64, map_size=64)


def source_params(args):
    """The genomes of --brain in the source, with the genome index first."""
    from evolutionary_neural_networks import snapshot

    if args.genomes:
        data = snapshot.load_genomes(args.genomes)
        genome, alive = data["genome_params"], None
    else:
        data = snapshot.load(args.snapshot)
        a = data["world_state"].agent_states
        genome, alive = a.genome_params, np.asarray(a.alive)
    if args.brain not in data["brain_types"]:
        raise ValueError(f"the source has no {args.brain} genomes (types: {data['brain_types']})")
    pick = np.asarray(genome["type"]) == data["brain_types"].index(args.brain)
    if alive is not None:
        pick &= alive
    if not pick.any():
        raise ValueError(f"the source has no living {args.brain} agents")
    idx = np.flatnonzero(pick)
    import jax

    return jax.tree.map(lambda x: np.asarray(x)[idx], genome["params"][args.brain])


def _skill(food: np.ndarray, rand: float, greedy: float) -> np.ndarray:
    span = greedy - rand
    return (food - rand) / span if span > 0 else np.full_like(food, np.nan, dtype=np.float64)


def _finite(x: float) -> float | None:
    v = float(x)
    return v if np.isfinite(v) else None


def _fmt(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "n/a"


def _archive_row(gen) -> dict:
    """`log.jsonl` fields for a behavior-archive generation (empty in size mode)."""
    stats = getattr(gen, "archive_stats", None)
    if stats is None:
        return {}
    lo, hi = stats["desc_min"], stats["desc_max"]
    return {
        "archive_cells_filled": int(stats["cells_filled"]),
        "archive_cells_seen": int(stats["cells_seen"]),
        "desc_move_min": float(lo[0]),
        "desc_move_max": float(hi[0]),
        "desc_action_min": float(lo[1]),
        "desc_action_max": float(hi[1]),
        "desc_plast_min": float(lo[2]),
        "desc_plast_max": float(hi[2]),
    }


def _ref_food(arena, seeds: list[int], batch: int) -> dict[str, float]:
    import jax

    names = ("random", "greedy", "forager")
    template = arena.template(jax.random.PRNGKey(0))
    ref_genomes = [arena.genome(ref, template) for ref in names]
    if arena.num_alive > 1:
        groups = [[g] * arena.num_alive for g in ref_genomes]
        food = arena.run_group(groups, seeds, batch=batch).food.reshape(len(names), len(seeds), arena.num_alive)
        return {n: float(food[i].mean()) for i, n in enumerate(names)}
    food = arena.run(ref_genomes, seeds, batch=batch).food.reshape(len(names), len(seeds))
    return {n: float(food[i].mean()) for i, n in enumerate(names)}


def main(argv=None) -> int:
    args = parse_args(argv)
    from evolutionary_neural_networks.es.search import parse_race_seeds, race_kept_count

    try:
        race_seeds = parse_race_seeds(getattr(args, "race_seeds", None))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if (
        not 0 < args.elites <= args.population
        or not 1 <= args.bench_top <= args.elites
        or min(args.seeds, args.generations, args.bench_every, args.bench_seeds, args.steps, args.batch) < 1
    ):
        print(
            "need 0 < --elites <= --population, 1 <= --bench-top <= --elites, "
            "and --seeds, --generations, --bench-every, --bench-seeds, --steps, --batch of at least 1",
            file=sys.stderr,
        )
        return 2
    if race_seeds is not None and args.elites > race_kept_count(args.population):
        print(
            f"need --elites <= {race_kept_count(args.population)} with --race-seeds "
            "(elites are selected from the genomes kept after stage 1)",
            file=sys.stderr,
        )
        return 2
    import jax

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import BENCHMARKS, SEED_OFFSET, food_spawned
    from evolutionary_neural_networks.bench.score import Scorer
    from evolutionary_neural_networks.brains.growing import learning_off as growing_learning_off
    from evolutionary_neural_networks.brains.growing import network_size as _growing_size
    from evolutionary_neural_networks.brains.hebbian import learning_off as hebbian_learning_off
    from evolutionary_neural_networks.es.search import (
        VAL_SEED_START,
        ArenaSearch,
        MultiArenaSearch,
        race_seed_sets,
        take,
        train_seeds,
    )

    config = dict(source_config(args))
    grow_overrides = {
        "GROW_HIDDEN_MAX": args.grow_hidden_max,
        "GROW_INIT_CONNS": args.grow_init_conns,
        "GROW_COST_SYNAPSE": args.grow_cost_synapse,
        "GROW_COST_NEURON": args.grow_cost_neuron,
        "GROW_COST_HORMONE": args.grow_cost_hormone,
        "GROW_MUT_ADD_CONN": args.mut_add_conn,
        "GROW_MUT_DEL_CONN": args.mut_del_conn,
        "GROW_MUT_ADD_NEURON": args.mut_add_neuron,
        "GROW_MUT_DEL_NEURON": args.mut_del_neuron,
        "GROW_CROP_VISION": True if args.grow_crop_vision else None,
        "GROW_HORMONES": args.grow_hormones,
        "GROW_HORMONES_PHASIC": True if args.grow_hormones_phasic else None,
        "GROW_STDP": True if args.grow_stdp else None,
        "GROW_LIFETIME_RIGL": False if args.grow_no_lifetime_rigl else None,
        "GROW_SYNAPSE_LEVELS": args.grow_synapse_levels,
        "GROW_SYNAPSE_SLOTS": args.grow_synapse_slots,
        "GROW_CANDIDATES": args.grow_candidates,
        "GROW_RETINA": True if args.grow_retina else None,
        "GROW_PREDICTIVE": True if args.grow_predictive else None,
        "DEATH_PENALTY": args.death_penalty,
        "MAX_ENERGY": args.max_energy,
        "ALLOW_CARRY": True if args.allow_carry else None,
        "CARRY_CAPACITY": args.carry_capacity,
        "CARRY_MOVE_COST": args.carry_move_cost,
        "REPRODUCE_THRESHOLD": args.reproduce_threshold,
        "REPRODUCE_COST": args.reproduce_cost,
        "SCOUT_VISION_RANGE": args.scout_vision_range,
        "ASYM_CUE_POLARITY": True if args.asym_cue_polarity else None,
    }
    for k, v in grow_overrides.items():
        if v is not None:
            config[k] = v

    if args.mut_std is None:
        args.mut_std = float(config["MUTATION_STD"])
    benchmarks = tuple(b.strip() for b in args.benchmark.split(",") if b.strip())
    unknown = [b for b in (*benchmarks, *([args.held_out] if args.held_out else ())) if b not in BENCHMARKS]
    if not benchmarks or unknown:
        print(f"unknown benchmark {unknown!r}; known: {sorted(BENCHMARKS)}", file=sys.stderr)
        return 2
    if getattr(args, "selection", "mean_share") == "lexicase" and len(benchmarks) < 2:
        print(
            "--selection lexicase needs a comma-separated --benchmark list with at least two benchmarks",
            file=sys.stderr,
        )
        return 2
    reserve = (4 if args.brain == "growing" else 0) if args.speciate_reserve is None else args.speciate_reserve
    if reserve < 0:
        print("need --speciate-reserve >= 0", file=sys.stderr)
        return 2
    if not (0.0 <= args.crossover_rate <= 1.0) or not (0.0 <= args.crossover_overlap <= 1.0):
        print("need 0.0 <= --crossover-rate, --crossover-overlap <= 1.0", file=sys.stderr)
        return 2
    off_fn = {"hebbian": hebbian_learning_off, "growing": growing_learning_off}.get(args.brain)
    mixed = len(benchmarks) > 1
    search = (
        MultiArenaSearch(
            config,
            args.brain,
            benchmarks,
            steps=args.steps,
            batch=args.batch,
            death_fitness_penalty=args.death_fitness_penalty,
        )
        if mixed
        else ArenaSearch(
            config,
            args.brain,
            steps=args.steps,
            batch=args.batch,
            benchmark=benchmarks[0],
            group_mode=args.group_mode,
            death_fitness_penalty=args.death_fitness_penalty,
        )
    )
    if not mixed and (
        search._arena.config.get("GROW_SOCIAL")
        or int(search._arena.config.get("PREDATORS", 0)) > 0
        or bool(search._arena.config.get("ALLOW_CARRY", False))
        or float(search._arena.config.get("MAX_ENERGY", 0.0)) > 0.0
        or float(search._arena.config.get("DEATH_PENALTY", 0.0)) > 0.0
    ):
        for key in (
            "GROW_SOCIAL",
            "GROW_IMITATION",
            "GROW_VIEW_AGENTS",
            "GROW_MSG_CHANNELS",
            "GROW_CROP_VISION",
            "VISION_RANGE",
            "SCOUT_VISION_RANGE",
            "ASYM_CUE_POLARITY",
            "SPAWN_MIN_SEP",
            "SPAWN_MAX_SEP",
            "HEAR_RANGE",
            "MESSAGE_COST",
            "AGENT_NUM_VIEW_AGENTS",
            "ALLOW_CARRY",
            "CARRY_CAPACITY",
            "CARRY_MOVE_COST",
            "MAX_ENERGY",
            "DEATH_PENALTY",
            "REPRODUCE_THRESHOLD",
            "REPRODUCE_COST",
            "PREDATORS",
            "NUM_BOTS",
            "AGENT_NUM_VIEW_BOTS",
            "BOT_STEP_RATIO",
            "HIT_STRENGTH",
            "HIT_COST",
            "HIT_DISTANCE_DECAY",
            "HIT_STEAL_FRACTION",
            "PRED_SPEED",
            "PRED_SIGHT_RANGE",
            "PRED_ATTACK_RANGE",
            "PRED_DAMAGE",
            "PRED_INITIAL_ENERGY",
            "PRED_RETREAT_ENERGY",
            "PRED_REGEN",
            "PRED_RESPAWN_STEPS",
            "PRED_SPAWN_MIN_DIST",
            "PRED_CARCASS_FOOD",
        ):
            if key in search._arena.config:
                config[key] = search._arena.config[key]
    growing_n_out = search._n_out

    def growing_size(params):
        return _growing_size(params, n_out=growing_n_out)

    rng = jax.random.PRNGKey(args.seed)
    rng, rng_init = jax.random.split(rng)
    try:
        pop, source = initial_population(args, search, rng_init)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2

    out = pathlib.Path(args.out or f"runs/es-{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "source": source, "config": config}, indent=1))
    val_seeds = list(range(VAL_SEED_START, VAL_SEED_START + args.bench_seeds))
    bench_seeds = list(range(args.bench_seeds))

    def _eval_held_out(top_params, row_dict: dict, meta_dict: dict) -> None:
        if not args.held_out:
            return
        from evolutionary_neural_networks.bench.arena import Arena

        ho_search = ArenaSearch(config, args.brain, steps=args.steps, batch=args.batch, benchmark=args.held_out)
        ho_ref_arena = Arena(config, (args.brain,), steps=args.steps, benchmark=args.held_out)
        ho_sp = food_spawned(ho_ref_arena.config, args.steps)
        ho_refs = _ref_food(ho_ref_arena, bench_seeds, min(args.batch, 256))
        ho_f = ho_search.food(top_params, bench_seeds).mean(axis=1)
        ho_sh = ho_f / ho_sp if ho_sp > 0 else np.zeros_like(ho_f)
        row_dict["held_out_benchmark"] = args.held_out
        row_dict["held_out_food_rank0"] = float(ho_f[0])
        row_dict["held_out_food_top"] = float(ho_f.mean())
        row_dict["held_out_share_top"] = float(ho_sh.mean())
        row_dict["held_out_forager"] = ho_refs["forager"]
        ho_off_str = ""
        if off_fn is not None:
            ho_off = ho_search.food(off_fn(top_params), bench_seeds).mean(axis=1)
            row_dict["held_out_food_top_learning_off"] = float(ho_off.mean())
            row_dict["held_out_share_top_learning_off"] = float(ho_off.mean() / ho_sp) if ho_sp > 0 else 0.0
            ho_off_str = f", off {row_dict['held_out_food_top_learning_off']:.1f}"
        meta_dict["held_out"] = {
            "benchmark": args.held_out,
            "food_spawned": ho_sp,
            "references": ho_refs,
            "food_top": row_dict["held_out_food_top"],
            "share_top": row_dict["held_out_share_top"],
        }
        print(
            f"held-out {args.held_out} (seeds 0..{args.bench_seeds - 1}; forager {ho_refs['forager']:.1f}): "
            f"rank0 {row_dict['held_out_food_rank0']:.1f}, top {args.bench_top} "
            f"{row_dict['held_out_food_top']:.1f} ({100.0 * row_dict['held_out_share_top']:.1f}%){ho_off_str}",
            flush=True,
        )

    if mixed:
        return _run_mixed(
            args,
            config,
            benchmarks,
            search,
            pop,
            source,
            out,
            val_seeds,
            bench_seeds,
            reserve,
            off_fn,
            growing_size,
            _eval_held_out,
            rng,
        )

    scorer = Scorer(config, (args.brain,), seeds=args.bench_seeds, steps=args.steps, benchmark=benchmarks[0])
    spawned = food_spawned(scorer.arena.config, args.steps)
    group_mult = float(scorer.arena.num_alive)
    refs_val = _ref_food(scorer.arena, val_seeds, scorer.batch)
    rand_val, greedy_val, forager_val = refs_val["random"], refs_val["greedy"], refs_val["forager"]
    cross_str = f", crossover {args.crossover_rate} (ov>={args.crossover_overlap})" if args.crossover_rate > 0 else ""
    race_str = (
        f", seed racing {race_seeds[0]} then {race_seeds[1]} seeds (top {race_kept_count(args.population)} kept)"
        if race_seeds is not None
        else ""
    )
    archive_str = ", behavior archive (8 reserved slots)" if getattr(args, "archive_mode", "size") == "behavior" else ""
    print(
        f"{args.population} {args.brain} genomes ({source}), {args.elites} elites (reserve {reserve}), "
        f"{args.seeds} seeds, mutation {args.mut_std}{cross_str}{race_str}{archive_str}; "
        f"{benchmarks[0]} (n={scorer.arena.num_alive}) "
        f"val random {rand_val:.1f}, forager {forager_val:.1f} ({100.0 * forager_val * group_mult / spawned:.1f}%)"
    )

    t0 = time.perf_counter()
    first, next_seed = resume_state(args)
    rng = jax.random.fold_in(rng, first)
    best_val = -np.inf
    best_gen = -1
    if (out / "genomes-best.npz").exists():
        bmeta = snapshot.load_genomes(out / "genomes-best.npz").get("meta", {})
        best_val = float(bmeta.get("best_val_score", -np.inf))
        best_gen = int(bmeta.get("best_generation", -1))
    with open(out / "log.jsonl", "a") as log:
        for gen in range(first, first + args.generations):
            rng, rng_gen = jax.random.split(rng)
            stage2_seeds = None
            if race_seeds is None:
                seeds_gen = train_seeds(next_seed, args.seeds)
                next_seed += args.seeds
            else:
                seeds_gen, stage2_seeds, next_seed = race_seed_sets(next_seed, race_seeds)
            g = search.step(
                rng_gen,
                pop,
                seeds_gen,
                args.elites,
                args.mut_std,
                reserve=reserve,
                crossover_rate=args.crossover_rate,
                crossover_overlap=args.crossover_overlap,
                race_stage2_seeds=stage2_seeds,
                archive_mode=getattr(args, "archive_mode", "size"),
            )
            fit = g.fitness[g.order]
            row = {"generation": gen, "fitness_max": fit[0], "fitness_elites": fit[: args.elites].mean(),
                   "fitness_mean": fit.mean(), "sec": round(time.perf_counter() - t0, 1)}  # fmt: skip
            if race_seeds is not None and g.stage1_fitness is not None and g.stage2_fitness is not None:
                row.update(
                    stage1_mean=float(np.mean(g.stage1_fitness)),
                    stage1_max=float(np.max(g.stage1_fitness)),
                    stage2_mean=float(np.nanmean(g.stage2_fitness)),
                    stage2_max=float(np.nanmax(g.stage2_fitness)),
                    stage1_seeds=race_seeds[0],
                    stage2_seeds=race_seeds[1],
                    race_kept=int(len(g.kept_indices)),
                )
            row.update(_archive_row(g))
            last = gen == first + args.generations - 1
            if (gen + 1) % args.bench_every == 0 or last:
                top = take(pop, g.order[: args.bench_top])
                eval_food = search.food_mixed if args.group_mode == "mixed" else search.food
                food = eval_food(top, val_seeds).mean(axis=1)
                share = food * group_mult / spawned if spawned > 0 else np.zeros_like(food)
                skill = _skill(food, rand_val, greedy_val)  # deprecated greedy-normalized score
                row.update(
                    food_rank0=float(food[0]),
                    food_best=float(food.max()),
                    food_top=float(food.mean()),
                    share_rank0=float(share[0]),
                    share_top=float(share.mean()),
                    val_forager=forager_val,
                    skill_rank0=_finite(skill[0]),
                    skill_best=_finite(skill.max()),
                    skill_top=_finite(skill.mean()),
                )
                if off_fn is not None:  # the same genomes with all learning off: what learning adds
                    f_off = eval_food(off_fn(top), val_seeds).mean(axis=1)
                    row["food_top_learning_off"] = float(f_off.mean())
                    row["share_top_learning_off"] = float(f_off.mean() * group_mult / spawned) if spawned > 0 else 0.0
                    row["skill_top_learning_off"] = _finite(_skill(f_off, rand_val, greedy_val).mean())
                if args.brain == "growing":
                    c_top, h_top = growing_size(top)
                    row["conns_top_mean"] = float(np.asarray(c_top).mean())
                    row["conns_top_max"] = float(np.asarray(c_top).max())
                    row["hidden_top_mean"] = float(np.asarray(h_top).mean())
                    row["hidden_top_max"] = float(np.asarray(h_top).max())
                elites = take(pop, g.order[: args.elites])
                agents = [{"rank": i, "fitness": float(fit[i])} for i in range(args.elites)]
                for i, (fv, sh, s) in enumerate(zip(food, share, skill, strict=True)):
                    agents[i]["val_food"] = float(fv)
                    agents[i]["food"] = float(fv)
                    agents[i]["food_share"] = float(sh)
                    agents[i]["val_skill"] = _finite(s)
                    agents[i]["skill"] = _finite(s)
                genome = {"type": np.zeros(args.elites, np.int32), "params": {args.brain: elites}}
                meta = {
                    "search": str(out),
                    "generation": gen,
                    "next_train_seed": next_seed,
                    "benchmark": args.benchmark,
                    "food_spawned": spawned,
                    "val_seeds": [SEED_OFFSET + s for s in val_seeds],
                    "val_references": refs_val,
                }
                if race_seeds is not None:
                    meta["race_seeds"] = list(race_seeds)
                    meta["race_kept"] = int(len(g.kept_indices)) if g.kept_indices is not None else None
                if getattr(args, "archive_mode", "size") == "behavior":
                    meta["archive_mode"] = "behavior"
                off = (
                    f", off {row['food_top_learning_off']:.1f} ({100.0 * row['share_top_learning_off']:.1f}%)"
                    if "food_top_learning_off" in row
                    else ""
                )
                size_str = (
                    f", conns {row['conns_top_mean']:.1f}, hid {row['hidden_top_mean']:.1f}"
                    if "conns_top_mean" in row
                    else ""
                )
                print(
                    f"gen {gen + 1}: fit best {fit[0]:.1f}, mean {row['fitness_mean']:.1f}; "
                    f"{args.benchmark} val rank0 {row['food_rank0']:.1f} ({100.0 * row['share_rank0']:.1f}%), "
                    f"top {args.bench_top} {row['food_top']:.1f} ({100.0 * row['share_top']:.1f}%)"
                    f"{off}{size_str} | forager {forager_val:.1f} ({row['sec']:.0f} s)",
                    flush=True,
                )
                if last:
                    # Score the held-out benchmark seeds 0..bench_seeds-1 once at the end of the search.
                    refs_b = _ref_food(scorer.arena, bench_seeds, scorer.batch)
                    rand_b, greedy_b, forager_b = refs_b["random"], refs_b["greedy"], refs_b["forager"]
                    b_food = eval_food(top, bench_seeds).mean(axis=1)
                    b_share = b_food * group_mult / spawned if spawned > 0 else np.zeros_like(b_food)
                    b_skill = _skill(b_food, rand_b, greedy_b)
                    row.update(
                        bench_food_rank0=float(b_food[0]),
                        bench_food_best=float(b_food.max()),
                        bench_food_top=float(b_food.mean()),
                        bench_share_rank0=float(b_share[0]),
                        bench_share_top=float(b_share.mean()),
                        bench_forager=forager_b,
                        bench_skill_rank0=_finite(b_skill[0]),
                        bench_skill_best=_finite(b_skill.max()),
                        bench_skill_top=_finite(b_skill.mean()),
                    )
                    if off_fn is not None:
                        bf_off = eval_food(off_fn(top), bench_seeds).mean(axis=1)
                        row["bench_food_top_learning_off"] = float(bf_off.mean())
                        row["bench_share_top_learning_off"] = (
                            float(bf_off.mean() * group_mult / spawned) if spawned > 0 else 0.0
                        )
                        row["bench_skill_top_learning_off"] = _finite(_skill(bf_off, rand_b, greedy_b).mean())
                    for i, (fv, sh, s) in enumerate(zip(b_food, b_share, b_skill, strict=True)):
                        agents[i]["food"] = float(fv)
                        agents[i]["food_share"] = float(sh)
                        agents[i]["skill"] = _finite(s)
                    meta["seeds"] = [SEED_OFFSET + s for s in bench_seeds]
                    meta["references"] = refs_b
                    b_off = (
                        f", off {row['bench_food_top_learning_off']:.1f} "
                        f"({100.0 * row['bench_share_top_learning_off']:.1f}%)"
                        if "bench_food_top_learning_off" in row
                        else ""
                    )
                    print(
                        f"final {args.benchmark} (held-out seeds 0..{args.bench_seeds - 1}; random {rand_b:.1f}, "
                        f"forager {forager_b:.1f} [{100.0 * forager_b * group_mult / spawned:.1f}%]): "
                        f"rank0 {row['bench_food_rank0']:.1f} ({100.0 * row['bench_share_rank0']:.1f}%), "
                        f"top {args.bench_top} {row['bench_food_top']:.1f} ({100.0 * row['bench_share_top']:.1f}%)"
                        f"{b_off}",
                        flush=True,
                    )
                    _eval_held_out(top, row, meta)
                snapshot.save_genomes(out / "genomes.npz", config, [args.brain], genome, agents, meta=meta)
                if row["food_top"] > best_val:
                    best_val = row["food_top"]
                    best_gen = gen
                    best_meta = {**meta, "best_val_score": float(best_val), "best_generation": gen}
                    snapshot.save_genomes(
                        out / "genomes-best.npz", config, [args.brain], genome, agents, meta=best_meta
                    )
            log.write(json.dumps({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()}) + "\n")
            log.flush()
            pop = g.params
    print(
        f"done: {args.generations} generations in {(time.perf_counter() - t0) / 60:.1f} min. Genomes: "
        f"{out / 'genomes.npz'} (best val gen {best_gen + 1}: {best_val:.1f} in {out / 'genomes-best.npz'})"
    )
    return 0


def _run_mixed(
    args,
    config,
    benchmarks,
    search,
    pop,
    source,
    out,
    val_seeds,
    bench_seeds,
    reserve,
    off_fn,
    growing_size,
    eval_held_out,
    rng,
) -> int:
    import jax

    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.bench.arena import SEED_OFFSET
    from evolutionary_neural_networks.es.search import parse_race_seeds, race_kept_count, take, train_seeds

    race_seeds = parse_race_seeds(getattr(args, "race_seeds", None))
    cross_str = f", crossover {args.crossover_rate} (ov>={args.crossover_overlap})" if args.crossover_rate > 0 else ""
    race_str = (
        f", seed racing {race_seeds[0]} then {race_seeds[1]} seeds (top {race_kept_count(args.population)} kept)"
        if race_seeds is not None
        else ""
    )
    archive_str = ", behavior archive (8 reserved slots)" if getattr(args, "archive_mode", "size") == "behavior" else ""
    selection = getattr(args, "selection", "mean_share")
    selection_str = ", epsilon-lexicase selection" if selection == "lexicase" else ""
    print(
        f"{args.population} {args.brain} genomes ({source}), {args.elites} elites (reserve {reserve}), "
        f"{args.seeds} seeds/gen across {list(benchmarks)}, mutation {args.mut_std}"
        f"{cross_str}{race_str}{archive_str}{selection_str}"
    )
    t0 = time.perf_counter()
    first, next_seed = resume_state(args)
    rng = jax.random.fold_in(rng, first)
    k_b = len(benchmarks)
    best_val = -np.inf
    best_gen = -1
    if (out / "genomes-best.npz").exists():
        bmeta = snapshot.load_genomes(out / "genomes-best.npz").get("meta", {})
        best_val = float(bmeta.get("best_val_score", -np.inf))
        best_gen = int(bmeta.get("best_generation", -1))
    with open(out / "log.jsonl", "a") as log:
        for gen in range(first, first + args.generations):
            rng, rng_gen = jax.random.split(rng)
            # Distribute seeds across training benchmarks (at least 1 seed per benchmark per generation).
            # With racing, the stage counts are distributed the same way, stage 1 for every benchmark first.
            stage2_by_b = None
            counts = race_seeds if race_seeds is not None else (args.seeds, 0)
            seeds_by_b = {}
            for b in benchmarks:
                per_b = max(1, (counts[0] + k_b - 1) // k_b)
                seeds_by_b[b] = train_seeds(next_seed, per_b)
                next_seed += per_b
            if race_seeds is not None:
                stage2_by_b = {}
                for b in benchmarks:
                    per_b2 = max(1, (counts[1] + k_b - 1) // k_b)
                    stage2_by_b[b] = train_seeds(next_seed, per_b2)
                    next_seed += per_b2
            g = search.step(
                rng_gen,
                pop,
                seeds_by_b,
                args.elites,
                args.mut_std,
                reserve=reserve,
                crossover_rate=args.crossover_rate,
                crossover_overlap=args.crossover_overlap,
                race_stage2_seeds_by_bench=stage2_by_b,
                archive_mode=getattr(args, "archive_mode", "size"),
                selection=selection,
            )
            fit = g.fitness[g.order]
            row: dict = {
                "generation": gen,
                "fitness_max": float(fit[0]),
                "fitness_elites": float(fit[: args.elites].mean()),
                "fitness_mean": float(fit.mean()),
                "sec": round(time.perf_counter() - t0, 1),
            }
            if race_seeds is not None and g.stage1_fitness is not None and g.stage2_fitness is not None:
                row.update(
                    stage1_mean=float(np.mean(g.stage1_fitness)),
                    stage1_max=float(np.max(g.stage1_fitness)),
                    stage2_mean=float(np.nanmean(g.stage2_fitness)),
                    stage2_max=float(np.nanmax(g.stage2_fitness)),
                    stage1_seeds=race_seeds[0],
                    stage2_seeds=race_seeds[1],
                    race_kept=int(len(g.kept_indices)),
                )
            row.update(_archive_row(g))
            if g.lexicase_cases_used is not None:
                row.update(
                    lexicase_cases_mean=float(np.mean(g.lexicase_cases_used)),
                    lexicase_cases_used=[int(c) for c in g.lexicase_cases_used],
                    lexicase_distinct_parents=int(g.lexicase_distinct_parents),
                    lexicase_picks=int(len(g.lexicase_cases_used)),
                )
            last = gen == first + args.generations - 1
            if (gen + 1) % args.bench_every == 0 or last:
                top = take(pop, g.order[: args.bench_top])
                val_shares, off_shares, parts = [], [], []
                for b in benchmarks:
                    f = search.food(top, val_seeds, b).mean(axis=1)
                    sh = f / search.spawned[b] if search.spawned[b] > 0 else np.zeros_like(f)
                    row[f"val_{b}_food_top"] = float(f.mean())
                    row[f"val_{b}_share_top"] = float(sh.mean())
                    val_shares.append(float(sh.mean()))
                    parts.append(f"{b}={f.mean():.1f}")
                    if off_fn is not None:
                        fo = search.food(off_fn(top), val_seeds, b).mean(axis=1)
                        row[f"val_{b}_food_off"] = float(fo.mean())
                        off_shares.append(float(fo.mean() / search.spawned[b]) if search.spawned[b] > 0 else 0.0)
                row["share_top"] = float(np.mean(val_shares))
                if off_shares:
                    row["share_top_learning_off"] = float(np.mean(off_shares))
                size_str = ""
                if args.brain == "growing":
                    c_top, h_top = growing_size(top)
                    row["conns_top_mean"] = float(np.asarray(c_top).mean())
                    row["conns_top_max"] = float(np.asarray(c_top).max())
                    row["hidden_top_mean"] = float(np.asarray(h_top).mean())
                    row["hidden_top_max"] = float(np.asarray(h_top).max())
                    size_str = f", conns {row['conns_top_mean']:.1f}, hid {row['hidden_top_mean']:.1f}"
                elites = take(pop, g.order[: args.elites])
                agents = [{"rank": i, "fitness": float(fit[i])} for i in range(args.elites)]
                genome = {"type": np.zeros(args.elites, np.int32), "params": {args.brain: elites}}
                meta: dict = {
                    "search": str(out),
                    "generation": gen,
                    "next_train_seed": next_seed,
                    "benchmarks": list(benchmarks),
                    "val_seeds": [SEED_OFFSET + s for s in val_seeds],
                }
                if race_seeds is not None:
                    meta["race_seeds"] = list(race_seeds)
                    meta["race_kept"] = int(len(g.kept_indices)) if g.kept_indices is not None else None
                if getattr(args, "archive_mode", "size") == "behavior":
                    meta["archive_mode"] = "behavior"
                if selection == "lexicase":
                    meta["selection"] = "lexicase"
                off_s = f", off {100.0 * row['share_top_learning_off']:.2f}%" if off_shares else ""
                print(
                    f"gen {gen + 1}: mean_share {100.0 * row['share_top']:.2f}%{off_s}{size_str} | "
                    f"{', '.join(parts)} ({row['sec']:.0f} s)",
                    flush=True,
                )
                if last:
                    b_parts = []
                    for b in benchmarks:
                        bf = search.food(top, bench_seeds, b).mean(axis=1)
                        bsh = bf / search.spawned[b] if search.spawned[b] > 0 else np.zeros_like(bf)
                        row[f"bench_{b}_food_top"] = float(bf.mean())
                        row[f"bench_{b}_share_top"] = float(bsh.mean())
                        off_p = ""
                        if off_fn is not None:
                            bfo = search.food(off_fn(top), bench_seeds, b).mean(axis=1)
                            row[f"bench_{b}_food_off"] = float(bfo.mean())
                            off_p = f" (off {bfo.mean():.1f})"
                        b_parts.append(f"{b}={bf.mean():.1f}{off_p}")
                    meta["seeds"] = [SEED_OFFSET + s for s in bench_seeds]
                    print(f"final mixed (seeds 0..{args.bench_seeds - 1}): {', '.join(b_parts)}", flush=True)
                    eval_held_out(top, row, meta)
                snapshot.save_genomes(out / "genomes.npz", config, [args.brain], genome, agents, meta=meta)
                if row["share_top"] > best_val:
                    best_val = row["share_top"]
                    best_gen = gen
                    best_meta = {**meta, "best_val_score": float(best_val), "best_generation": gen}
                    snapshot.save_genomes(
                        out / "genomes-best.npz", config, [args.brain], genome, agents, meta=best_meta
                    )
            log.write(json.dumps({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()}) + "\n")
            log.flush()
            pop = g.params
    print(f"done: {args.generations} generations in {(time.perf_counter() - t0) / 60:.1f} min. Genomes: "
          f"{out / 'genomes.npz'} (best val gen {best_gen + 1}: {100.0 * best_val:.2f}% in "
          f"{out / 'genomes-best.npz'})")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
