"""Run the 5-mode counterfactual vision ablation on a saved genome checkpoint or scripted baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.brains.genome_io import load_init_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import RandomAgent, ReactiveForager
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, SPAWN_LAYOUTS, EnvironmentMix
from evolutionary_neural_networks.scenarios.foraging_eval import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.scenarios.vision_ablation import (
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
    parser.add_argument("--physics-ticks", type=int, default=1)
    parser.add_argument("--fluid-flow", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=ABLATION_MODES, default=list(ABLATION_MODES))
    return parser.parse_args(argv)


def _load_target(args: argparse.Namespace):
    """Build `(brain, genome)` for either a saved `GrowingBrain` checkpoint or a scripted baseline."""
    if args.scripted == "reactive":
        brain = ReactiveForager()
        return brain, brain.default_params()
    if args.scripted == "random":
        return RandomAgent(), {}
    genome = load_init_genome(args.genome)
    ret_channels = int(genome["ret_w0"].shape[1]) if "ret_w0" in genome else 1
    evolve_retina = "ret_mask" in genome
    brain = GrowingBrain(matter_brain_config(retina_out_channels=ret_channels, retina_evolve=evolve_retina))
    return brain, genome


def main(argv: list[str] | None = None) -> int:
    """Run the requested vision ablations and print the formatted table."""
    args = _parse_args(argv)
    chem = compile_catalog()
    brain, genome = _load_target(args)
    world_cfg = WorldConfig(
        grid=Config(*args.grid),
        body=BodyConfig(),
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
