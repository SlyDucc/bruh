#!/usr/bin/env python3
"""Measure a full matter evolution generation for ADR 0012 Gate 5.

The default workload uses Stage 1 dimensions. For the historical Gate 5 workload,
pass --pop 256 --agents-per-world 16 --elites 32 --steps 400 --physics-ticks 4.
Project the time for 600 generations against the 20-minute RTX 5080 target.

The measured interval includes grouping, the rollout, the mean fitness over seeds,
selection and mutation. Episode fitness sums the reward deltas and adds final energy.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from types import SimpleNamespace

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain, make_mutator
from evolutionary_neural_networks.scenarios.evolution.evolve import evolve_population
from evolutionary_neural_networks.scenarios.runner import stage1_defaults as sizes
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.sim_adapter import native
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_map, tree_stack
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells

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
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    parser.add_argument("--grid", nargs=3, type=int, default=list(sizes.GRID), metavar=("X", "Y", "Z"))
    parser.add_argument("--elites", type=int, default=sizes.ELITES, help="unchanged genomes kept per generation")
    parser.add_argument("--mut-std", type=float, default=0.05, help="mutation noise size")
    parser.add_argument("--gens", type=int, default=3, help="timed generations after one warmup generation")
    parser.add_argument("--target-gens", type=int, default=600, help="generation count for the projection")
    parser.add_argument("--bar-minutes", type=float, default=20.0, help="ADR 0012 RTX 5080 bar in minutes")
    parser.add_argument("--out", type=pathlib.Path, help="JSON report path")
    parser.add_argument("--fluid-flow", action="store_true", help="measure the full ADR 0020 face solver")
    parser.add_argument("--no-write", action="store_true", help="print the report but do not write it")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny CPU check: pop 16, 4 agents per world, 1 seed, 20 steps, 1 timed generation, 8 x 8 x 8 grid",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        cuda = torch.device(args.device).type == "cuda"
        args.out = DEFAULT_OUT.with_name("matter_gate5_cuda.json") if cuda else DEFAULT_OUT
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
        states.append(init_world(world_cfg, chem, brain, rng.key(seed), spawn_pos=spawn_pos, cells=cells))
    return tree_stack(states)


def _setup_run(args):
    groups = args.pop // args.agents_per_world
    worlds = groups * args.seeds
    chem = compile_catalog()
    brain_cfg = matter_brain_config(architecture=args.architecture)
    brain = make_brain(brain_cfg)
    world_cfg = WorldConfig(
        grid=Config(*args.grid),
        fluid_flow=args.fluid_flow,
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
    )
    mutate_fn = make_mutator(brain_cfg)
    states = _initial_states(world_cfg, chem, brain, worlds, args.agents_per_world)
    genomes = random_population(brain, args.pop, 0)

    def eval_gen(states_, world_genomes):
        final, stacked = run_steps(states_, world_genomes, chem, brain, world_cfg, args.steps, rate_start_tick=0)
        return stacked["reward_delta"].sum(dim=1) + final.bodies.energy

    def evolve_gen(genomes_, fitness, key):
        return evolve_population(genomes_, fitness, key, args.elites, args.mut_std, mutate_fn=mutate_fn)

    def reduce_fitness(fitness_world):
        shaped = fitness_world.reshape(groups, args.seeds, args.agents_per_world)
        fitness = shaped.mean(dim=1).reshape(args.pop)
        if not torch.isfinite(fitness).all():
            raise ValueError("nonfinite fitness")
        return fitness

    return SimpleNamespace(
        groups=groups,
        worlds=worlds,
        states=states,
        genomes=genomes,
        eval_gen=eval_gen,
        evolve_gen=evolve_gen,
        reduce_fitness=reduce_fitness,
    )


def world_genomes(genomes, groups: int, seeds: int, agents: int):
    """Expand `(pop, ...)` genomes to `(worlds, agents, ...)` per group and seed."""
    worlds = groups * seeds

    def expand(x):
        shaped = x.reshape(groups, agents, *x.shape[1:])
        tiled = torch.broadcast_to(shaped[:, None], (groups, seeds, agents, *x.shape[1:]))
        return tiled.reshape(worlds, agents, *x.shape[1:])

    return tree_map(expand, genomes)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _time_generation(ctx, args):
    master = rng.key(12345)
    genomes = ctx.genomes
    eval_times = []
    evolve_times = []
    synchronize(args.device)
    for generation in range(args.gens + 1):
        start = time.perf_counter()
        master, gen_key = rng.split(master)
        batch = world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world)
        fitness_world = ctx.eval_gen(ctx.states, batch)
        synchronize(args.device)
        evaluated = time.perf_counter()
        genomes = ctx.evolve_gen(genomes, ctx.reduce_fitness(fitness_world), gen_key)
        synchronize(args.device)
        finished = time.perf_counter()
        if generation:
            eval_times.append(evaluated - start)
            evolve_times.append(finished - evaluated)
    return eval_times, evolve_times


def generation_stats(args, worlds, samples):
    """Use the median latency for rates and the mean for the Gate 5 projection."""
    if not np.isfinite(samples).all() or min(samples) <= 0:
        raise ValueError("generation times must be finite and positive")
    q1, median, q3 = map(float, np.percentile(samples, [25, 50, 75]))
    mean = float(np.mean(samples))
    projected = mean * args.target_gens / 60
    world_steps = worlds * args.steps
    return {
        "generation_s": samples,
        "mean_gen_s": mean,
        "median_gen_s": median,
        "iqr_gen_s": q3 - q1,
        "generations_per_sec": 1 / median,
        "world_steps_per_gen": world_steps,
        "world_steps_per_sec": world_steps / median,
        "projected_minutes": projected,
        "meets_bar_on_this_device": projected <= args.bar_minutes,
    }


def emit_report(args, report):
    report["architecture"] = args.architecture
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return report


def _write_report(args, worlds, eval_times, evolve_times) -> dict:
    """Build and print the Gate 5 results, then save them unless --no-write was set."""
    cuda = torch.device(args.device).type == "cuda"
    mean_eval_s = float(np.mean(eval_times))
    mean_evolve_s = float(np.mean(evolve_times))
    samples = [a + b for a, b in zip(eval_times, evolve_times, strict=True)]
    report = {
        "device": args.device,
        "device_kind": torch.cuda.get_device_name(args.device) if cuda else "cpu",
        "torch_version": torch.__version__,
        "sim": native.replay_settings(),
        "fluid_flow": args.fluid_flow,
        "movement_backend": "cuda" if cuda else "cpp",
        "peak_bytes": torch.cuda.max_memory_allocated(args.device) if cuda else None,
        "pop": args.pop,
        "agents_per_world": args.agents_per_world,
        "seeds": args.seeds,
        "steps": args.steps,
        "physics_ticks": args.physics_ticks,
        "grid": [int(size) for size in args.grid],
        "elites": args.elites,
        "mut_std": args.mut_std,
        "gens_timed": args.gens,
        "worlds": worlds,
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
    print(f"mean_eval_s: {mean_eval_s:.3f}  mean_evolve_s: {mean_evolve_s:.3f}  mean_gen_s: {report['mean_gen_s']:.3f}")
    print(f"world_steps_per_sec: {report['world_steps_per_sec']:.1f}")
    projected = report["projected_minutes"]
    print(f"projected_minutes ({args.target_gens} gens): {projected:.2f}  bar_minutes: {args.bar_minutes}")
    print(f"meets_bar_on_this_device: {report['meets_bar_on_this_device']}")
    return emit_report(args, report)


def main(argv=None) -> dict:
    """Run the selected benchmark and print its JSON report."""
    args = parse_args(argv)
    with torch.device(args.device):
        ctx = _setup_run(args)
        eval_times, evolve_times = _time_generation(ctx, args)
        return _write_report(args, ctx.worlds, eval_times, evolve_times)


if __name__ == "__main__":
    main()
