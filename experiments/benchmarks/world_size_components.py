"""Time the main parts of one batched world step for ADR 0025.

Each component starts with the same inputs. Times include the final device wait.
The physics entry covers a complete scheduled step in Sim.
"""

import argparse
import json
import statistics
import time

import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.evaluation.foraging import spawn_pos
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.scenarios.world import WorldConfig, act_step, init_world, settle_step
from evolutionary_neural_networks.scenarios.world.brain_io import brain_actions
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.tensors import tree_map, tree_stack


def parse_args(argv=None):
    """Parse the grid, batch, and timing arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    parser.add_argument("--worlds", type=int, default=4, help="batched worlds")
    parser.add_argument("--agents", type=int, default=16, help="agents in each world")
    parser.add_argument("--reps", type=int, default=7, help="timed calls for each part; the median is reported")
    args = parser.parse_args(argv)
    if min(args.worlds, args.agents, args.reps) < 1:
        parser.error("worlds, agents and repetitions must be positive")
    return args


def _median_ms(fn, args) -> float:
    """Return the median time per batch in milliseconds after one warmup."""
    samples = []
    cuda = torch.device(args.device).type == "cuda"
    for repetition in range(args.reps + 1):
        start = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(args.device)
        if repetition:
            samples.append(time.perf_counter() - start)
    return round(statistics.median(samples) * 1000.0, 3)


def components(args):
    chem = compile_catalog()
    brain = GrowingBrain(matter_brain_config())
    config = WorldConfig(grid=Config(*args.grid), max_agents=args.agents)
    states = []
    for world in range(args.worlds):
        cells = build_ecosystem_cells(config.grid, chem, 1000 + world)
        spawns = spawn_pos(cells, chem, args.agents)
        states.append(init_world(config, chem, brain, rng.key(world), spawn_pos=spawns, cells=cells))
    state = tree_stack(states)
    population = random_population(brain, args.worlds * args.agents, 0)
    genomes = tree_map(lambda x: x.unflatten(0, (args.worlds, args.agents)), population)
    rates = pass_rates_for_ticks(config.physics_ticks)

    def sense():
        return observe_world(state, chem, config)

    obs = sense()

    def think():
        return brain_actions(brain, config.body, genomes, state.brain_carry, obs, state.bodies.alive)

    logits, _ = think()

    def act():
        return act_step(state.cells, state.bodies, logits, chem, config.body, state.key)

    acted = act()
    cells, bodies, cost = acted.resolved[:3]

    def physics():
        return run_ticks(cells, chem, acted.physics_key, 0, config.physics_ticks, rates=rates)

    settled_cells = physics()

    def settle():
        return settle_step(bodies, settled_cells, chem, config.body, acted.energy_before, acted.health_before, cost)

    return {
        "sense": sense,
        "brain": think,
        "apply_actions": act,
        "passes_one_step": physics,
        "burial_and_body_effects": settle,
    }


def main(argv=None) -> dict:
    """Time every part and print one JSON report."""
    args = parse_args(argv)
    report = {
        "device": args.device,
        "grid": args.grid,
        "worlds": args.worlds,
        "agents": args.agents,
        "reps": args.reps,
        "unit": "median ms for one call over all worlds",
    }
    with torch.device(args.device):
        for name, fn in components(args).items():
            report[name] = _median_ms(fn, args)
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    main()
