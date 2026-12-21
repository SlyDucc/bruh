#!/usr/bin/env python3
"""Measure a full matter evolution generation for ADR 0012 Gate 5.

The default workload uses Stage 1 dimensions. For the historical Gate 5 workload,
pass --pop 256 --agents-per-world 16 --elites 32 --steps 400 --physics-ticks 4.
Project the time for 600 generations against the 20-minute RTX 5080 target.
Use --parallel-actions to measure the rounds from ADR 0025.

The retired training loop drove the bench arena and cannot run matter worlds.
This script calls run_steps, reduces fitness over seeds and calls scenarios.evolution.evolve.evolve_population
for elite selection and mutation. It uses the growing-aware mutator from brains.mutate because
plain Gaussian noise would corrupt the binary masks in a GrowingBrain genome.

Episode fitness sums the stacked reward deltas and adds final energy.
The static step count lets run_steps return the full stack without another scan.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.matter.agents import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.flow import flow_pass
from evolutionary_neural_networks.matter.passes.move import idle_move_blocks
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, rate_cycle_period
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population
from evolutionary_neural_networks.scenarios.runner import stage1_defaults as sizes
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "matter_gate5.json"


def parse_args(argv=None):
    """Parse the Gate 5 measurement arguments, with `--smoke` overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pop", type=int, default=sizes.POP, help="population size; must divide by --agents-per-world")
    parser.add_argument("--agents-per-world", type=int, default=sizes.AGENTS_PER_WORLD, help="agents sharing one world")
    parser.add_argument("--seeds", type=int, default=sizes.SEEDS, help="evaluation seeds per generation")
    parser.add_argument("--steps", type=int, default=sizes.STEPS, help="agent steps per episode")
    parser.add_argument("--physics-ticks", type=int, default=sizes.PHYSICS_TICKS, help="physics ticks per step")
    parser.add_argument("--parallel-actions", action="store_true", help="resolve independent actions in rounds")
    parser.add_argument("--grid", nargs=3, type=int, default=list(sizes.GRID), metavar=("X", "Y", "Z"))
    parser.add_argument("--elites", type=int, default=sizes.ELITES, help="unchanged genomes kept per generation")
    parser.add_argument("--mut-std", type=float, default=0.05, help="mutation noise size")
    parser.add_argument("--gens", type=int, default=3, help="timed generations after one warmup generation")
    parser.add_argument("--target-gens", type=int, default=600, help="generation count for the projection")
    parser.add_argument("--bar-minutes", type=float, default=20.0, help="ADR 0012 RTX 5080 bar in minutes")
    parser.add_argument("--out", type=pathlib.Path, help="JSON report path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fluid-flow", action="store_true", help="measure the full ADR 0020 face solver")
    mode.add_argument("--compare-move", type=int, metavar="CAPACITY", help="compare full and sparse movement")
    mode.add_argument(
        "--move-activity", action="store_true", help="sample movement masks on the initial population instead of timing"
    )
    parser.add_argument("--no-write", action="store_true", help="print the report but do not write it")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny CPU check: pop 16, 4 agents per world, 1 seed, 20 steps, 1 timed generation, 8 x 8 x 8 grid",
    )
    args = parser.parse_args(argv)
    if args.compare_move is not None and args.compare_move < 1:
        parser.error("--compare-move requires a positive capacity")
    if args.out is None:
        args.out = DEFAULT_OUT
        if args.move_activity:
            args.out = DEFAULT_OUT.with_name("matter_gate5_activity.json")
        elif args.compare_move is not None:
            args.out = DEFAULT_OUT.with_name("matter_gate5_compare.json")
    if args.smoke:
        args.pop = 16
        args.agents_per_world = 4
        args.seeds = 1
        args.steps = 20
        args.gens = 1
        args.grid = [8, 8, 8]
        args.elites = 4
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        parser.error("--pop must be a positive multiple of --agents-per-world")
    if not 1 <= args.elites <= args.pop:
        parser.error("--elites must be from 1 to --pop")
    if args.seeds < 1 or args.steps < 1 or args.physics_ticks < 1 or args.gens < 1:
        parser.error("--seeds, --steps, --physics-ticks, and --gens must be at least 1")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("--grid sizes must be even and at least 4")
    return args


def _even_picks(count: int, total: int) -> np.ndarray:
    """Return `count` evenly spaced indices into `total` candidates."""
    if count == 1:
        return np.array([total // 2])
    return np.rint(np.linspace(0, total - 1, count)).astype(int)


def _initial_states(world_cfg, chem, brain, n_worlds: int, agents: int):
    """Stack `n_worlds` seeded demo worlds, as in the viewer reset path."""
    states = []
    for world in range(n_worlds):
        seed = 1000 + world
        cells, candidates = build_demo_cells(world_cfg.grid, chem, seed)
        spawn_pos = None
        if candidates is not None and len(candidates) >= agents:
            spawn_pos = candidates[_even_picks(agents, len(candidates))]
        states.append(init_world(world_cfg, chem, brain, jax.random.PRNGKey(seed), spawn_pos=spawn_pos, cells=cells))
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)


def _world_genomes(genomes, groups: int, seeds: int, agents: int):
    """Expand `(pop, ...)` genomes to `(worlds, agents, ...)` per group and seed."""
    worlds = groups * seeds

    def expand(x):
        shaped = x.reshape(groups, agents, *x.shape[1:])
        tiled = jnp.broadcast_to(shaped[:, None], (groups, seeds, agents, *x.shape[1:]))
        return tiled.reshape(worlds, agents, *x.shape[1:])

    return jax.tree.map(expand, genomes)


def _timed(fn, *fn_args):
    """Run `fn`, block until ready, and return `(result, elapsed seconds)`."""
    start = time.perf_counter()
    out = fn(*fn_args)
    jax.block_until_ready(out)
    return out, time.perf_counter() - start


def _setup_run(args):
    """Build the Gate 5 chem/brain/worlds and the jitted generation pieces."""
    groups = args.pop // args.agents_per_world
    worlds = groups * args.seeds
    chem = compile_catalog()
    brain_cfg = matter_brain_config()
    brain = GrowingBrain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(*args.grid),
        body=BodyConfig(parallel_actions=args.parallel_actions),
        fluid_flow=args.fluid_flow,
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
    )
    mutate_fn = growing_mutator(brain_cfg)
    states = _initial_states(world_cfg, chem, brain, worlds, args.agents_per_world)
    genomes = random_population(brain, args.pop, 0)

    def evaluator(config):
        @jax.jit
        def eval_gen(states_, world_genomes):
            final, stacked = jax.vmap(lambda s, g: run_steps(s, g, chem, brain, config, args.steps, rate_start_tick=0))(
                states_, world_genomes
            )
            reward_sum = stacked["reward_delta"].sum(axis=1)
            return reward_sum + final.bodies.energy

        return eval_gen

    @jax.jit
    def evolve_gen(genomes_, fitness, key):
        return evolve_population(genomes_, fitness, key, args.elites, args.mut_std, mutate_fn=mutate_fn)

    def reduce_fitness(fitness_world):
        shaped = fitness_world.reshape(groups, args.seeds, args.agents_per_world)
        return shaped.mean(axis=1).reshape(args.pop)

    return SimpleNamespace(
        chem=chem,
        brain=brain,
        config=world_cfg,
        groups=groups,
        worlds=worlds,
        states=states,
        genomes=genomes,
        eval_gen=evaluator(world_cfg),
        evaluator=evaluator,
        evolve_gen=evolve_gen,
        reduce_fitness=reduce_fitness,
    )


def _time_generation(ctx, args):
    """Run one warmup generation, then time `args.gens` more generations."""
    master = jax.random.PRNGKey(12345)
    master, warm_key = jax.random.split(master)
    genomes = ctx.genomes
    fitness_world, compile_eval_s = _timed(
        ctx.eval_gen, ctx.states, _world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world)
    )
    genomes, compile_evolve_s = _timed(ctx.evolve_gen, genomes, ctx.reduce_fitness(fitness_world), warm_key)
    eval_times = []
    evolve_times = []
    for _gen in range(args.gens):
        master, gen_key = jax.random.split(master)
        fitness_world, eval_s = _timed(
            ctx.eval_gen, ctx.states, _world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world)
        )
        genomes, evolve_s = _timed(ctx.evolve_gen, genomes, ctx.reduce_fitness(fitness_world), gen_key)
        eval_times.append(eval_s)
        evolve_times.append(evolve_s)
    return compile_eval_s, compile_evolve_s, eval_times, evolve_times


def _write_report(args, worlds, compile_eval_s, compile_evolve_s, eval_times, evolve_times, costs) -> dict:
    """Build the Gate 5 report dict, print it, and write the JSON file."""
    mean_eval_s = float(np.mean(eval_times))
    mean_evolve_s = float(np.mean(evolve_times))
    mean_gen_s = mean_eval_s + mean_evolve_s
    world_steps_per_gen = worlds * args.steps
    projected_minutes = mean_gen_s * args.target_gens / 60.0
    report = {
        "device": str(jax.devices()[0]),
        "fluid_flow": args.fluid_flow,
        "movement_s_base_pressure_full": costs,
        "peak_bytes": args.peak_bytes,
        "pop": args.pop,
        "agents_per_world": args.agents_per_world,
        "seeds": args.seeds,
        "steps": args.steps,
        "physics_ticks": args.physics_ticks,
        "parallel_actions": args.parallel_actions,
        "grid": [int(size) for size in args.grid],
        "elites": args.elites,
        "mut_std": args.mut_std,
        "gens_timed": args.gens,
        "worlds": worlds,
        "world_steps_per_gen": world_steps_per_gen,
        "compile_eval_s": float(compile_eval_s),
        "compile_evolve_s": float(compile_evolve_s),
        "mean_eval_s": mean_eval_s,
        "mean_evolve_s": mean_evolve_s,
        "mean_gen_s": mean_gen_s,
        "world_steps_per_sec": world_steps_per_gen / mean_eval_s if mean_eval_s > 0 else float("inf"),
        "target_gens": args.target_gens,
        "projected_minutes": float(projected_minutes),
        "bar_minutes": args.bar_minutes,
        "meets_bar_on_this_device": bool(projected_minutes <= args.bar_minutes),
        "smoke": bool(args.smoke),
        "note": "measures matter.world.run_steps + elite selection + growing mutation; plasticity on",
    }
    print(f"device: {report['device']}")
    print(f"worlds: {worlds}  world_steps_per_gen: {world_steps_per_gen}")
    print(f"compile_eval_s: {report['compile_eval_s']:.3f}  compile_evolve_s: {report['compile_evolve_s']:.3f}")
    print(f"mean_eval_s: {mean_eval_s:.3f}  mean_evolve_s: {mean_evolve_s:.3f}  mean_gen_s: {mean_gen_s:.3f}")
    print(f"world_steps_per_sec: {report['world_steps_per_sec']:.1f}")
    print(f"projected_minutes ({args.target_gens} gens): {projected_minutes:.2f}  bar_minutes: {args.bar_minutes}")
    print(f"meets_bar_on_this_device: {report['meets_bar_on_this_device']}")
    return _emit_report(args, report)


def _emit_report(args, report):
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return report


def _movement_activity(ctx, args):
    """Probe every offset on the same snapshots at the start of each pass cycle.

    A shifted block can have different neighbors. Counts describe independent
    predictions for each phase, never permission to sleep across ticks.
    """
    # A pass at rate r takes 8*r ticks to visit each offset before the schedule can restart at zero.
    period = 8 * rate_cycle_period(DEFAULT_PASS_RATES)
    stride = period // math.gcd(period, args.physics_ticks)
    genomes = _world_genomes(ctx.genomes, ctx.groups, args.seeds, args.agents_per_world)

    def sample(state, genome):
        def body(current, _):
            def active_count(phase):
                return jnp.sum(~idle_move_blocks(current.cells, ctx.chem, phase))

            counts = jax.vmap(active_count)(jnp.arange(8))
            following, _ = run_steps(current, genome, ctx.chem, ctx.brain, ctx.config, stride, rate_start_tick=0)
            return following, counts

        return jax.lax.scan(body, state, None, length=math.ceil(args.steps / stride))[1]

    counts = np.asarray(jax.jit(jax.vmap(sample))(ctx.states, genomes))
    blocks = math.prod(args.grid) // 8
    batch = counts.sum(axis=0) / (ctx.worlds * blocks)
    report = {
        "device": jax.devices()[0].device_kind,
        "parallel_actions": args.parallel_actions,
        "grid": args.grid,
        "pop": args.pop,
        "seeds": args.seeds,
        "agents_per_world": args.agents_per_world,
        "worlds": ctx.worlds,
        "steps": args.steps,
        "physics_ticks": args.physics_ticks,
        "snapshot_stride_steps": stride,
        "snapshots": len(batch),
        "blocks_per_world": blocks,
        "mean_active_fraction_by_phase": batch.mean(axis=0).tolist(),
        "max_active_fraction_by_phase": batch.max(axis=0).tolist(),
        "mean_idle_fraction": float(1 - batch.mean()),
        "note": "All offsets independently sampled before agent actions. No movement skipped.",
    }
    return _emit_report(args, report)


def _compare_movement(ctx, args):
    """Alternate execution order and advance a single population after exact fitness checks."""
    sparse = ctx.evaluator(replace(ctx.config, move_capacity=args.compare_move))
    genomes = ctx.genomes
    master = jax.random.PRNGKey(12345)
    paths = {"full": ctx.eval_gen, "sparse": sparse}
    results = {}
    compiled = {}
    for n in range(args.gens + 1):
        master, key = jax.random.split(master)
        inputs = (ctx.states, _world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world))
        jax.block_until_ready(inputs)
        scores = {}
        times = {}
        for name in paths if n % 2 else reversed(paths):
            if n == 0:
                start = time.perf_counter()
                compiled[name] = paths[name].lower(*inputs).compile()
                results[name] = {
                    "compile_s": time.perf_counter() - start,
                    "temporary_bytes": compiled[name].memory_analysis().temp_size_in_bytes,
                    "generation_s": [],
                }
            scores[name], times[name] = _timed(compiled[name], *inputs)
        np.testing.assert_array_equal(scores["full"], scores["sparse"])
        genomes, evolve_s = _timed(ctx.evolve_gen, genomes, ctx.reduce_fitness(scores["full"]), key)
        if n:
            for name in paths:
                results[name]["generation_s"].append(times[name] + evolve_s)
    for path in results.values():
        path["median_s"] = float(np.median(path["generation_s"]))
    report = {
        "device": jax.devices()[0].device_kind,
        "parallel_actions": args.parallel_actions,
        "grid": args.grid,
        "worlds": ctx.worlds,
        "pop": args.pop,
        "seeds": args.seeds,
        "steps": args.steps,
        "physics_ticks": args.physics_ticks,
        "capacity": args.compare_move,
        "note": "Matched per-world fitness. Both paths include the same evolution time.",
        **results,
    }
    return _emit_report(args, report)


def _flow_cost(ctx):
    """Time matched full-grid movement calls on the initial Gate 5 batch after compilation."""
    keys = jax.random.split(jax.random.key(0), ctx.worlds)
    for iterations, paths in ((0, False), (16, False), (16, True)):

        def tick(c, k, n=iterations, p=paths):
            return flow_pass(c, ctx.chem, k, 0, iterations=n, paths=p)

        run = jax.jit(jax.vmap(tick))
        inputs = ctx.states.cells, keys
        _timed(run, *inputs)
        times = [_timed(run, *inputs)[1] for _ in range(21)]
        yield float(np.median(times))


def main(argv=None) -> dict:
    """Run the selected benchmark and print its JSON report."""
    args = parse_args(argv)
    ctx = _setup_run(args)
    if args.compare_move is not None:
        return _compare_movement(ctx, args)
    if args.move_activity:
        return _movement_activity(ctx, args)
    compile_eval_s, compile_evolve_s, eval_times, evolve_times = _time_generation(ctx, args)
    args.peak_bytes = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
    costs = list(_flow_cost(ctx)) if args.fluid_flow else None
    return _write_report(args, ctx.worlds, compile_eval_s, compile_evolve_s, eval_times, evolve_times, costs)


if __name__ == "__main__":
    main()
