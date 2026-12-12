"""Runs a single-benchmark direct-selection search to completion."""

from __future__ import annotations

import json
import pathlib
import sys
import time

from evolutionary_neural_networks.es.cli import initial_population, parse_args, source_config
from evolutionary_neural_networks.es.run_mixed import _run_mixed
from evolutionary_neural_networks.es.run_single import _eval_held_out, _run_single

_SYNC_KEYS = (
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
)


def _args_error(args, race_seeds) -> str | None:
    from evolutionary_neural_networks.es.search import race_kept_count

    if (
        not 0 < args.elites <= args.population
        or not 1 <= args.bench_top <= args.elites
        or min(args.seeds, args.generations, args.bench_every, args.bench_seeds, args.steps, args.batch) < 1
    ):
        return (
            "need 0 < --elites <= --population, 1 <= --bench-top <= --elites, "
            " and --seeds, --generations, --bench-every, --bench-seeds, --steps, --batch of at least 1"
        )
    if race_seeds is not None and args.elites > race_kept_count(args.population):
        return (
            f"need --elites <= {race_kept_count(args.population)} with --race-seeds "
            " (elites are selected from the genomes kept after stage 1)"
        )
    return None


def _grow_overrides(args) -> dict:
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
    return grow_overrides


def _make_search(args, config, benchmarks):
    from evolutionary_neural_networks.brains.growing import learning_off as growing_learning_off
    from evolutionary_neural_networks.brains.hebbian import learning_off as hebbian_learning_off
    from evolutionary_neural_networks.es.search import ArenaSearch, MultiArenaSearch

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
    return search, off_fn


def _sync_arena_config(config, search, mixed) -> None:
    if not mixed and (
        search._arena.config.get("GROW_SOCIAL")
        or int(search._arena.config.get("PREDATORS", 0)) > 0
        or bool(search._arena.config.get("ALLOW_CARRY", False))
        or float(search._arena.config.get("MAX_ENERGY", 0.0)) > 0.0
        or float(search._arena.config.get("DEATH_PENALTY", 0.0)) > 0.0
    ):
        for key in _SYNC_KEYS:
            if key in search._arena.config:
                config[key] = search._arena.config[key]


def _make_growing_size(search):
    from evolutionary_neural_networks.brains.growing import network_size

    n_out = search._n_out

    def growing_size(params):
        return network_size(params, n_out=n_out)

    return growing_size


def main(argv=None) -> int:
    args = parse_args(argv)
    from evolutionary_neural_networks.es.search import parse_race_seeds

    try:
        race_seeds = parse_race_seeds(getattr(args, "race_seeds", None))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    error = _args_error(args, race_seeds)
    if error is not None:
        print(error, file=sys.stderr)
        return 2

    from evolutionary_neural_networks.bench.arena import BENCHMARKS

    config = dict(source_config(args))
    for k, v in _grow_overrides(args).items():
        if v is not None:
            config[k] = v
    if args.mut_std is None:
        args.mut_std = float(config["MUTATION_STD"])
    benchmarks = tuple(b.strip() for b in args.benchmark.split(",") if b.strip())
    unknown = [b for b in (*benchmarks, *([args.held_out] if args.held_out else ())) if b not in BENCHMARKS]
    if not benchmarks or unknown:
        print(f"unknown benchmark {unknown!r}; known: {sorted(BENCHMARKS)}", file=sys.stderr)
        return 2
    reserve = (4 if args.brain == "growing" else 0) if args.speciate_reserve is None else args.speciate_reserve
    if reserve < 0:
        print("need --speciate-reserve >= 0", file=sys.stderr)
        return 2
    if not (0.0 <= args.crossover_rate <= 1.0) or not (0.0 <= args.crossover_overlap <= 1.0):
        print("need 0.0 <= --crossover-rate, --crossover-overlap <= 1.0", file=sys.stderr)
        return 2
    mixed = len(benchmarks) > 1
    search, off_fn = _make_search(args, config, benchmarks)
    _sync_arena_config(config, search, mixed)
    growing_size = _make_growing_size(search)
    return _dispatch(args, config, benchmarks, search, off_fn, growing_size, mixed, reserve, race_seeds)


def _dispatch(args, config, benchmarks, search, off_fn, growing_size, mixed, reserve, race_seeds) -> int:
    import jax

    from evolutionary_neural_networks.es.search import VAL_SEED_START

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

    def eval_held_out(top_params, row_dict, meta_dict):
        return _eval_held_out(args, config, off_fn, bench_seeds, top_params, row_dict, meta_dict)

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
            eval_held_out,
            rng,
        )
    return _run_single(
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
        rng,
        race_seeds,
    )
