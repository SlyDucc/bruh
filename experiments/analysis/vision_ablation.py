"""Run the 5-mode counterfactual vision ablation on a saved genome checkpoint or scripted baseline.

A genome keeps the world and body settings saved with it. A flag overrides its saved setting.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import torch

from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.environments import DEFAULT_ENVIRONMENT, SPAWN_LAYOUTS, EnvironmentMix
from evolutionary_neural_networks.scenarios.environments.patchwork import REGION_SIDE
from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.scenarios.evaluation.lifetime import forage_world
from evolutionary_neural_networks.scenarios.evaluation.vision_ablation import (
    ABLATION_MODES,
    format_ablation_table,
    run_vision_ablation,
)
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.scripted import RandomAgent, ReactiveForager
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer.saved_genome import load_saved_genome

# Used when neither a flag nor the checkpoint gives the setting.
_WORLD_DEFAULTS = {
    "environment": DEFAULT_ENVIRONMENT,
    "region_side": REGION_SIDE,
    "region_biomes": "",
    "spawn": "spread",
    "grid": [32, 16, 32],
    "agents_per_world": 8,
    "physics_ticks": 4,
    "fluid_flow": False,
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--genome", type=Path, help="saved genome .npz checkpoint to evaluate")
    target.add_argument("--scripted", choices=("reactive", "random"), help="scripted baseline to evaluate")
    parser.add_argument("--environment", help="environment name or comma mix")
    parser.add_argument("--region-side", type=int, help="patchwork region width in cells")
    parser.add_argument("--region-biomes", help="comma list of patchwork region biomes")
    parser.add_argument("--spawn", choices=SPAWN_LAYOUTS)
    parser.add_argument("--grid", nargs=3, type=int, metavar=("X", "Y", "Z"))
    parser.add_argument("--agents-per-world", type=int)
    parser.add_argument("--seeds", type=int, default=8, help="number of consecutive holdout seeds")
    parser.add_argument("--seed-base", type=int, default=HOLDOUT_SEED_BASE)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--physics-ticks", type=int)
    parser.add_argument("--fluid-flow", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--vision-rays", action=argparse.BooleanOptionalAction, help="use 27 foveated forward rays for far vision"
    )
    parser.add_argument("--vision-range", type=int, help="ray length in cells when --vision-rays is set")
    parser.add_argument("--eat-cost", type=float, help="override BodyConfig.eat_cost energy cost")
    parser.add_argument("--modes", nargs="+", choices=ABLATION_MODES, default=list(ABLATION_MODES))
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    args = parser.parse_args(argv)
    if args.vision_range is not None and args.vision_range < 1:
        parser.error("--vision-range must be 1 or more")
    if args.eat_cost is not None and (not math.isfinite(args.eat_cost) or args.eat_cost < 0.0):
        parser.error("--eat-cost must be finite and 0 or more")
    return args


def _load_target(args: argparse.Namespace):
    """Return `(brain, genome, body, saved arguments)` for a saved checkpoint or a scripted baseline."""
    if args.scripted == "reactive":
        brain = ReactiveForager(vision_rays=bool(args.vision_rays))
        return brain, brain.default_params(), BodyConfig(), {}
    if args.scripted == "random":
        return RandomAgent(), torch.zeros((), dtype=torch.float32), BodyConfig(), {}
    saved = load_saved_genome(args.genome)
    return make_brain(saved.brain), saved.genome, saved.body, saved.arguments


def _resolve(args: argparse.Namespace, saved: dict, body: BodyConfig) -> argparse.Namespace:
    """Fill each world setting without a flag from `saved`, else from the script default, and name the defaults."""
    if saved.get("curriculum") == "lifetime":
        grid, environment = forage_world(saved["grid"], saved.get("smoke", False))
        saved = {**saved, "grid": grid, "environment": environment}
    if body.signal_channels > 1:  # The communication stage has one scout and one listener, and saves no count.
        saved = {**saved, "agents_per_world": saved.get("agents_per_world") or 2}
    values, missing = {}, []
    for name, default in _WORLD_DEFAULTS.items():
        value = getattr(args, name)
        if value is None:
            value = saved.get(name)
        if value is None:
            value = default
            missing.append(name)
        values[name] = value
    if args.genome and missing:
        print(f"not saved with the genome, using defaults: {', '.join(missing)}")
    return argparse.Namespace(**{**vars(args), **values})


def main(argv: list[str] | None = None) -> int:
    """Run the requested vision ablations and print the formatted table."""
    args = _parse_args(argv)
    with torch.device(args.device):
        return _execute(args)


def _execute(args: argparse.Namespace) -> int:
    chem = compile_catalog()
    brain, genome, body, saved = _load_target(args)
    args = _resolve(args, saved, body)
    flags = {name: getattr(args, name) for name in ("vision_rays", "vision_range", "eat_cost")}
    world_cfg = WorldConfig(
        grid=Config(*args.grid),
        body=replace(body, **{name: value for name, value in flags.items() if value is not None}),
        max_agents=args.agents_per_world,
        physics_ticks=args.physics_ticks,
        fluid_flow=args.fluid_flow,
    )
    print(
        f"environment={args.environment} spawn={args.spawn} grid={tuple(args.grid)} agents={args.agents_per_world} "
        f"physics_ticks={args.physics_ticks} fluid_flow={args.fluid_flow} vision_rays={world_cfg.body.vision_rays} "
        f"vision_range={world_cfg.body.vision_range} eat_cost={world_cfg.body.eat_cost}"
    )
    worlds = EnvironmentMix.from_options(args.environment, args.region_side, args.region_biomes)
    seeds = tuple(range(args.seed_base, args.seed_base + args.seeds))
    results = run_vision_ablation(
        brain, genome, chem, world_cfg, worlds, seeds=seeds, steps=args.steps, spawn=args.spawn, modes=tuple(args.modes)
    )
    print(format_ablation_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
