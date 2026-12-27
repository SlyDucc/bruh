#!/usr/bin/env python3
"""Time native physics and the Gate 5 agent rollout over a batch of worlds.

Compare run_steps with the same number of explicit step_world calls.
The generation projection covers only the rollout, excluding selection and mutation.
Each timing includes the final device wait and excludes setup, warmup and replay checks.
"""

import argparse
import json
import statistics
import time

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps, step_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.tensors import tree_map, tree_stack
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells


def parse_args(argv=None):
    """Parse the step-speed benchmark arguments, with `--smoke` overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=64, help="batched worlds (Gate-5 default 64)")
    parser.add_argument("--agents", type=int, default=16, help="agents per world (Gate-5 default 16)")
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    parser.add_argument("--physics-ticks", type=int, default=4, help="physics ticks per step (k)")
    parser.add_argument("--steps", type=int, default=100, help="steps in the full Gate-5 run_steps timing")
    parser.add_argument("--loop-calls", type=int, default=50, help="physics calls per sample (>= 40)")
    parser.add_argument("--reps", type=int, default=5, help="timed reps per measurement; median is reported")
    parser.add_argument("--episode-steps", type=int, default=400, help="steps per episode gen projection")
    parser.add_argument("--target-gens", type=int, default=600, help="generations in the projection")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny CPU check: 4 worlds x 4 agents, 8x8x8 grid, 5 steps, 2 reps",
    )
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    args = parser.parse_args(argv)
    if args.smoke:
        args.worlds = 4
        args.agents = 4
        args.grid = [8, 8, 8]
        args.steps = 5
        args.reps = 2
    if args.worlds < 1 or args.agents < 1:
        parser.error("--worlds and --agents must be at least 1")
    if args.loop_calls < 40:
        parser.error("--loop-calls must be at least 40 (in-loop timing contract)")
    if args.reps < 1 or args.steps < 1 or args.physics_ticks < 1 or args.episode_steps < 1 or args.target_gens < 1:
        parser.error("--reps, --steps, --physics-ticks, --episode-steps, and --target-gens must be at least 1")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("--grid sizes must be even and at least 4")
    return args


def _median_ms(fn, count, args):
    """Return median milliseconds per call and the final result."""
    cuda = torch.device(args.device).type == "cuda"
    samples = []
    for rep in range(args.reps + 1):
        start = time.perf_counter()
        result = fn()
        if cuda:
            torch.cuda.synchronize(args.device)
        if rep:
            samples.append(time.perf_counter() - start)
    return statistics.median(samples) * 1000 / count, result


def _build_bench_worlds(args, cfg, chem, brain):
    states = []
    for world in range(args.worlds):
        seed = 1000 + world
        cells, candidates = build_demo_cells(cfg.grid, chem, seed)
        spawn_pos = None
        if candidates is not None and len(candidates) >= args.agents:
            picks = np.rint(np.linspace(0, len(candidates) - 1, args.agents)).astype(int)
            spawn_pos = candidates[picks]
        states.append(init_world(cfg, chem, brain, rng.key(seed), spawn_pos=spawn_pos, cells=cells))
    flat_genomes = random_population(brain, args.worlds * args.agents, 0)
    genomes = tree_map(lambda x: x.unflatten(0, (args.worlds, args.agents)), flat_genomes)
    return tree_stack(states), genomes


def run_bench(args) -> dict:
    """Measure the batched physics schedule and compare both rollouts on identical inputs."""
    chem = compile_catalog()
    brain = GrowingBrain(matter_brain_config())
    cfg = WorldConfig(grid=Config(*args.grid), max_agents=args.agents, physics_ticks=args.physics_ticks)
    states, genomes = _build_bench_worlds(args, cfg, chem, brain)
    rates = pass_rates_for_ticks(cfg.physics_ticks)
    keys = rng.split(rng.key(0), args.worlds)

    def physics():
        cells = states.cells
        for i in range(args.loop_calls):
            cells = run_ticks(cells, chem, keys, i * cfg.physics_ticks, cfg.physics_ticks, rates=rates)
        return cells

    def reference():
        state = states
        rows = []
        for _ in range(args.steps):
            state, metrics = step_world(state, genomes, chem, brain, cfg)
            rows.append(metrics)
        return state, tree_stack(rows, dim=1)

    def rollout():
        return run_steps(states, genomes, chem, brain, cfg, args.steps, rate_start_tick=0)

    physics_ms, _ = _median_ms(physics, args.loop_calls, args)
    reference_ms, (ref_state, ref_metrics) = _median_ms(reference, args.steps, args)
    rollout_ms, (final, metrics) = _median_ms(rollout, args.steps, args)
    torch.testing.assert_close(metrics, ref_metrics, rtol=0, atol=0)
    material_match = torch.equal(final.cells.material, ref_state.cells.material)
    minutes_per_ms = args.episode_steps * args.target_gens / 60_000
    return {
        "backend": args.device,
        "worlds": args.worlds,
        "agents": args.agents,
        "grid": args.grid,
        "physics_ticks": args.physics_ticks,
        "steps": args.steps,
        "physics_new_ms_per_step": physics_ms,
        "gate5_new_ms_per_step": rollout_ms,
        "gate5_ref_ms_per_step": reference_ms,
        "gate5_speedup_pct": (1 - rollout_ms / reference_ms) * 100,
        "gate5_material_match": material_match,
        "projected_minutes_new": rollout_ms * minutes_per_ms,
        "projected_minutes_ref": reference_ms * minutes_per_ms,
    }


def main(argv=None) -> dict:
    """Run the benchmark and print the timing report."""
    args = parse_args(argv)
    with torch.device(args.device):
        report = run_bench(args)
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
