"""Check that the senses pay in the Stage 1 world before any evolution (ADR 0035).

The scripted `CarefulForager` must eat at least 1.5 times as much as the better of two `BlindForager` walks,
which use no sense, and at least 3 times as much as `RandomAgent`. All run on the same held-out worlds.
Exits 1 when the bar fails.

Run with `python experiments/gates/foraging_gate.py`. Pass `--environment` to check another world type.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import EVAL_SEED_BASE, ForagingEvaluator
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.scripted import BlindForager, CarefulForager, RandomAgent
from evolutionary_neural_networks.scenarios.stage_common import eval_keys, single_grouped
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

BLIND_FACTOR, RANDOM_FACTOR = 1.5, 3.0
AGENTS = {
    "random": RandomAgent(),
    "blind": BlindForager(),
    "patrol": BlindForager(patrol=True),
    "careful": CarefulForager(),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the gate options. The defaults are the Stage 1 settings, with more worlds."""
    stage = STAGES["stage1"].defaults
    parser = argparse.ArgumentParser(description="Check that the senses pay in the Stage 1 world.")
    parser.add_argument("--environment", default=stage["environment"], help="environment type (default: %(default)s)")
    parser.add_argument("--seeds", type=int, default=16, help="held-out worlds (default: %(default)s)")
    parser.add_argument("--copies", type=int, default=2, help="copies of each world (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=stage["steps"], help="steps per episode (default: %(default)s)")
    parser.add_argument("--grid", type=int, nargs=3, default=stage["grid"], metavar=("X", "Y", "Z"))
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    args = parser.parse_args(argv)
    if min(args.seeds, args.copies, args.steps) < 1:
        parser.error("--seeds, --copies and --steps must be 1 or more")
    return args


def measure(args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Return the mean food per agent of each scripted agent in each world."""
    stage = STAGES["stage1"].defaults
    agents = stage["agents_per_world"]
    cfg = WorldConfig(grid=Config(*args.grid), max_agents=agents, physics_ticks=stage["physics_ticks"])
    evaluator = ForagingEvaluator(
        compile_catalog(), cfg, args.steps, EnvironmentMix.from_options(args.environment), stage["spawn"]
    )
    keys = eval_keys(0, args.seeds)
    pairs = [(EVAL_SEED_BASE + index, key) for index, key in enumerate(keys)]
    food = {}
    for name, agent in AGENTS.items():
        params = agent.default_params() or torch.zeros(())
        eaten, _alive = evaluator.episode(agent, single_grouped(params, agents, args.copies), pairs)
        food[name] = eaten.mean(axis=(1, 2))
    return food


def main(argv: list[str] | None = None) -> int:
    """Print the food of each agent and return 0 when the senses pay."""
    args = parse_args(argv)
    with torch.device(args.device):
        food = measure(args)
    for name, worlds in food.items():
        error = worlds.std(ddof=1) / len(worlds) ** 0.5 if len(worlds) > 1 else float("nan")
        print(f"{name:8s} food {worlds.mean():6.1f} (standard error {error:.1f})")
    random, blind, patrol, careful = (float(food[name].mean()) for name in AGENTS)
    blind = max(blind, patrol)
    passed = careful > 0.0 and careful >= BLIND_FACTOR * blind and careful >= RANDOM_FACTOR * random
    print(f"{args.environment}: senses pay = {passed}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
