#!/usr/bin/env python3
"""Measure a full matter evolution generation for ADR 0012 Gate 5.

The default workload uses Stage 1 dimensions. For the historical Gate 5 workload,
pass --pop 256 --agents-per-world 16 --elites 32 --steps 400 --physics-ticks 4.
Project the time for 600 generations against the 20-minute RTX 5080 target.
Use --parallel-actions to measure the rounds from ADR 0025.

The retired training loop drove the bench arena and cannot run matter worlds.
This script calls run_steps, reduces fitness over seeds and calls scenarios.evolution.evolve.evolve_population
for elite selection and mutation. The brain registry supplies the selected architecture and its mutator.

Episode fitness sums the stacked reward deltas and adds final energy.
The static step count lets run_steps return the full stack without another scan.
"""

from __future__ import annotations

import argparse
import pathlib
import time
from contextlib import nullcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from gate5_probes import (
    compare_generations,
    compile_executable,
    emit_report,
    flow_cost,
    generation_stats,
    movement_activity,
    world_genomes,
)

from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.matter.agents import BodyConfig
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population
from evolutionary_neural_networks.scenarios.runner import stage1_defaults as sizes
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells
from sim import native
from sim.cells import Config
from sim.chemistry import compile_catalog
from sim.step import CUDA_PASSES

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "matter_gate5.json"


def parse_args(argv=None):
    """Parse the Gate 5 measurement arguments, with `--smoke` overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="growing", help="brain to evolve")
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
    mode.add_argument("--cuda", type=pathlib.Path, metavar="PATH", help="use the CUDA physics library at PATH")
    parser.add_argument("--cuda-passes", nargs="+", choices=CUDA_PASSES, help="select a subset with --cuda")
    mode.add_argument("--cuda-move", type=pathlib.Path, metavar="PATH", help="use only movement from the CUDA library")
    parser.add_argument("--compare", action="store_true", help="check fitness and time matched JAX and CUDA runs")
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
    _resolve_cuda(parser, args)
    if args.compare_move is not None and args.compare_move < 1:
        parser.error("--compare-move requires a positive capacity")
    if args.out is None:
        args.out = _report_path(args)
        if args.architecture != "growing":
            args.out = args.out.with_stem(f"{args.out.stem}_{args.architecture}")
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


def _resolve_cuda(parser, args):
    if args.cuda_passes and not args.cuda:
        parser.error("--cuda-passes requires --cuda")
    args.cuda_passes = tuple(args.cuda_passes or CUDA_PASSES) if args.cuda else ()
    if args.cuda_move:
        args.cuda, args.cuda_passes = args.cuda_move, ("move",)
    if args.compare and not args.cuda:
        parser.error("--compare requires --cuda or --cuda-move")


def _report_path(args):
    if args.compare:
        return DEFAULT_OUT.with_name("matter_gate5_cuda_compare.json")
    if args.move_activity:
        return DEFAULT_OUT.with_name("matter_gate5_activity.json")
    if args.compare_move is not None:
        return DEFAULT_OUT.with_name("matter_gate5_compare.json")
    if args.cuda is not None:
        return DEFAULT_OUT.with_name("matter_gate5_cuda.json")
    return DEFAULT_OUT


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


def _setup_run(args):
    if args.cuda is not None:
        from sim.cuda import register_cuda

        register_cuda(args.cuda)
    groups = args.pop // args.agents_per_world
    worlds = groups * args.seeds
    chem = compile_catalog()
    brain_cfg = matter_brain_config(architecture=args.architecture)
    brain = make_brain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(*args.grid),
        body=BodyConfig(parallel_actions=args.parallel_actions),
        fluid_flow=args.fluid_flow,
        cuda_passes=args.cuda_passes,
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
    )
    mutate_fn = make_mutator(brain_cfg)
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
    master, warm_key = jax.random.split(jax.random.PRNGKey(12345))
    genomes = ctx.genomes
    batch = world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world)
    evaluate, compile_eval_s, eval_bytes = compile_executable(ctx.eval_gen, ctx.states, batch)
    fitness_world = jax.block_until_ready(evaluate(ctx.states, batch))
    fitness = ctx.reduce_fitness(fitness_world)
    evolve, compile_evolve_s, evolve_bytes = compile_executable(ctx.evolve_gen, genomes, fitness, warm_key)
    genomes = evolve(genomes, fitness, warm_key)
    jax.block_until_ready((master, genomes))
    eval_times = []
    evolve_times = []
    for _gen in range(args.gens):
        start = time.perf_counter()
        master, gen_key = jax.random.split(master)
        batch = world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world)
        fitness_world = jax.block_until_ready(evaluate(ctx.states, batch))
        evaluated = time.perf_counter()
        genomes = evolve(genomes, ctx.reduce_fitness(fitness_world), gen_key)
        jax.block_until_ready((master, genomes))
        finished = time.perf_counter()
        eval_times.append(evaluated - start)
        evolve_times.append(finished - evaluated)
    return compile_eval_s, compile_evolve_s, eval_times, evolve_times, {"eval": eval_bytes, "evolve": evolve_bytes}


def _write_report(
    args, worlds, compile_eval_s, compile_evolve_s, eval_times, evolve_times, costs, *, movement, temporary_bytes=None
) -> dict:
    """Build the Gate 5 report dict, print it, and write the JSON file."""
    mean_eval_s = float(np.mean(eval_times))
    mean_evolve_s = float(np.mean(evolve_times))
    samples = [a + b for a, b in zip(eval_times, evolve_times, strict=True)]
    report = {
        "device": str(jax.devices()[0]),
        "device_kind": jax.devices()[0].device_kind,
        "jax_version": jax.__version__,
        "fluid_flow": args.fluid_flow,
        "movement_backend": movement,
        "cuda_passes": args.cuda_passes,
        "movement_s_base_pressure_full": costs,
        "peak_bytes": args.peak_bytes,
        "temporary_bytes": temporary_bytes,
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
        "compile_eval_s": float(compile_eval_s),
        "compile_evolve_s": float(compile_evolve_s),
        "eval_s": eval_times,
        "evolve_s": evolve_times,
        "mean_eval_s": mean_eval_s,
        "mean_evolve_s": mean_evolve_s,
        **generation_stats(args, worlds, samples),
        "target_gens": args.target_gens,
        "bar_minutes": args.bar_minutes,
        "smoke": bool(args.smoke),
        "note": "After one warmup, time each generation from key split through completion of the new population.",
    }
    print(f"device: {report['device']}")
    print(f"worlds: {worlds}  world_steps_per_gen: {report['world_steps_per_gen']}")
    print(f"compile_eval_s: {report['compile_eval_s']:.3f}  compile_evolve_s: {report['compile_evolve_s']:.3f}")
    print(f"mean_eval_s: {mean_eval_s:.3f}  mean_evolve_s: {mean_evolve_s:.3f}  mean_gen_s: {report['mean_gen_s']:.3f}")
    print(f"world_steps_per_sec: {report['world_steps_per_sec']:.1f}")
    projected = report["projected_minutes"]
    print(f"projected_minutes ({args.target_gens} gens): {projected:.2f}  bar_minutes: {args.bar_minutes}")
    print(f"meets_bar_on_this_device: {report['meets_bar_on_this_device']}")
    return emit_report(args, report)


def main(argv=None) -> dict:
    """Run the selected benchmark and print its JSON report."""
    args = parse_args(argv)
    partial = args.cuda and set(args.cuda_passes) != set(CUDA_PASSES)
    with native.reference() if partial else nullcontext():
        return _run(args)


def _run(args) -> dict:
    ctx = _setup_run(args)
    if args.compare or args.compare_move is not None:
        return compare_generations(ctx, args)
    if args.move_activity:
        return movement_activity(ctx, args)
    compile_eval_s, compile_evolve_s, eval_times, evolve_times, temporary_bytes = _time_generation(ctx, args)
    args.peak_bytes = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
    costs = list(flow_cost(ctx)) if args.fluid_flow else None
    movement = "cuda" if "move" in args.cuda_passes else "jax"
    first = jax.tree.map(lambda x: x[0], ctx.states.cells)
    if native.enabled(first, ctx.chem, ctx.states.key[0]):
        movement = "cpp" if jax.default_backend() == "cpu" else "cuda"
    return _write_report(
        args,
        ctx.worlds,
        compile_eval_s,
        compile_evolve_s,
        eval_times,
        evolve_times,
        costs,
        movement=movement,
        temporary_bytes=temporary_bytes,
    )


if __name__ == "__main__":
    main()
