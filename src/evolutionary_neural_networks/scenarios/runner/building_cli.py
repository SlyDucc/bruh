"""Parse building options and format the shared part of each Stage 4 progress line."""

import argparse
from pathlib import Path

from evolutionary_neural_networks.scenarios.runner.stage_cli import add_common_stage_args, check_stage_args
from evolutionary_neural_networks.scenarios.stages import Stage


def parse_building_args(
    parser: argparse.ArgumentParser, argv, definition: Stage, *, out_dir: Path, dimension: str, choices: tuple[int, int]
) -> argparse.Namespace:
    add_common_stage_args(
        parser,
        definition.defaults,
        out_dir=out_dir,
        after_physics=(
            lambda p: p.add_argument("--inventory-size", type=int),
            lambda p: p.add_argument(dimension, type=int, choices=choices),
            lambda p: p.add_argument("--bricks", type=int),
            lambda p: p.add_argument("--mix-fresh-frac", type=float),
        ),
    )
    args = parser.parse_args(argv)
    if args.smoke:
        vars(args).update(definition.smoke)
        if definition.smoke_suffix:
            args.out_dir = args.out_dir.with_name(args.out_dir.name + definition.smoke_suffix)
    check_stage_args(parser, args, solo_stage="Stage 4")
    if args.bricks < 1 or not 0.0 <= args.mix_fresh_frac <= 1.0:
        parser.error("--bricks must be 1 or more and --mix-fresh-frac must lie in [0, 1]")
    return args


def format_building_row(row: dict, details: str) -> str:
    evaluation = (
        f" eval={row['eval_food_plastic']:.2f}/{row['eval_building_verified_frac']:.2f}"
        f"/{row['eval_food_no_place']:.2f}/{row['eval_food_knockout']:.2f}"
        if "eval_food_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} {details} "
        f"verified={row['train_building_verified_frac']:.2f} hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
        f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{evaluation}"
    )
