"""Run the 5-mode counterfactual vision ablation on a saved genome checkpoint or scripted baseline."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax.numpy as jnp

from evolutionary_neural_networks.brains.genome_io import load_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import RandomAgent, ReactiveForager
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, SPAWN_LAYOUTS, EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.scenarios.evaluation.vision_ablation import (
    ABLATION_MODES,
    format_ablation_table,
    run_vision_ablation,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for counterfactual vision ablation."""
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--genome", type=Path, help="saved genome .npz checkpoint to evaluate")
    target.add_argument("--scripted", choices=("reactive", "random"), help="scripted baseline to evaluate")
    parser.add_argument("--environment", default=DEFAULT_ENVIRONMENT, help="environment name or comma mix")
    parser.add_argument("--spawn", choices=SPAWN_LAYOUTS, default="spread")
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], metavar=("X", "Y", "Z"))
    parser.add_argument("--agents-per-world", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=8, help="number of consecutive holdout seeds")
    parser.add_argument("--seed-base", type=int, default=HOLDOUT_SEED_BASE)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--physics-ticks", type=int, default=4)
    parser.add_argument("--fluid-flow", action="store_true")
    parser.add_argument("--vision-rays", action="store_true", help="use 27 foveated forward rays for far vision")
    parser.add_argument("--vision-range", type=int, default=24, help="ray length in cells when --vision-rays is set")
    parser.add_argument("--eat-cost", type=float, default=None, help="override BodyConfig.eat_cost energy cost")
    parser.add_argument("--modes", nargs="+", choices=ABLATION_MODES, default=list(ABLATION_MODES))
    args = parser.parse_args(argv)
    if args.vision_range < 1:
        parser.error("--vision-range must be 1 or more")
    if args.eat_cost is not None and (not math.isfinite(args.eat_cost) or args.eat_cost < 0.0):
        parser.error("--eat-cost must be finite and 0 or more")
    return args


def _load_target(args: argparse.Namespace):
    """Build `(brain, genome)` for either a saved `GrowingBrain` checkpoint or a scripted baseline."""
    if args.scripted == "reactive":
        brain = ReactiveForager(vision_rays=args.vision_rays)
        return brain, brain.default_params()
    if args.scripted == "random":
        return RandomAgent(), jnp.zeros((), jnp.float32)
    genome, loaded_cfg, _ = load_genome(args.genome, defaults=matter_brain_config())
    return GrowingBrain(loaded_cfg), genome


def main(argv: list[str] | None = None) -> int:
    """Run the requested vision ablations and print the formatted table."""
    args = _parse_args(argv)
    chem = compile_catalog()
    brain, genome = _load_target(args)
    body_kwargs: dict = {"vision_rays": args.vision_rays, "vision_range": args.vision_range}
    if args.eat_cost is not None:
        body_kwargs["eat_cost"] = float(args.eat_cost)
    world_cfg = WorldConfig(
        grid=Config(*args.grid),
        body=BodyConfig(**body_kwargs),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
        fluid_flow=args.fluid_flow,
    )
    worlds = EnvironmentMix.from_options(args.environment)
    seeds = tuple(range(args.seed_base, args.seed_base + args.seeds))
    results = run_vision_ablation(
        brain, genome, chem, world_cfg, worlds, seeds=seeds, steps=args.steps, spawn=args.spawn, modes=tuple(args.modes)
    )
    print(format_ablation_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
