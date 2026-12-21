"""Stage 4 step-up building evolution in the material world (ADR 0013)."""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.evaluation import building as building_eval
from evolutionary_neural_networks.scenarios.evaluation.building import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.building import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.building import train_step as _train_step
from evolutionary_neural_networks.scenarios.runner.stage_cli import add_common_stage_args, run_cli
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    StageSpec,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 4 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        mut_std=0.06,
        steps=300,
        grid=[14, 10, 14],
        out_dir=Path("runs/stage4-stepup-h2"),
        after_physics=(
            lambda parser: parser.add_argument("--inventory-size", type=int, default=4),
            lambda parser: parser.add_argument("--ledge-height", type=int, choices=(2, 3), default=2),
            lambda parser: parser.add_argument("--bricks", type=int, default=14),
            lambda parser: parser.add_argument("--mix-fresh-frac", type=float, default=0.5),
        ),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 4, 1, 2
        args.seeds, args.eval_seeds, args.eval_every = 2, 2, 1
        args.steps, args.gens, args.grid = 20, 2, [12, 10, 12]
        args.physics_ticks = 1
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "-smoke")
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if args.agents_per_world != 1:
        p.error("Stage 4 is solo-only: --agents-per-world must be 1")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop; --seeds/--eval-seeds/--eval-every/--gens/--steps must be 1 or more")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    if args.bricks < 1 or not 0.0 <= args.mix_fresh_frac <= 1.0:
        p.error("--bricks must be 1 or more and --mix-fresh-frac must lie in [0, 1]")
    return args


def _setup(args):
    return building_eval.setup(args, compile_catalog(), building_eval.STEP_UP)


def _format_row(row: dict) -> str:
    eval_bit = (
        f" eval={row['eval_food_plastic']:.2f}/{row['eval_building_verified_frac']:.2f}"
        f"/{row['eval_food_no_place']:.2f}/{row['eval_food_knockout']:.2f}"
        if "eval_food_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} "
        f"placed={row['train_placed_in_apron_mean']:.2f} "
        f"standing={row['train_step_standing_frac']:.2f} reached={row['train_reached_ledge_frac']:.2f} "
        f"verified={row['train_building_verified_frac']:.2f} hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
        f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{eval_bit}"
    )


STAGE = StageSpec(
    setup=_setup,
    train_step=_train_step,
    evaluate_best=_evaluate_best,
    format_row=_format_row,
    build_summary=_build_summary,
)


def main(argv: list[str] | None = None) -> int:
    """Run Stage 4 evolution and return 0."""
    return run_cli(STAGE, parse_args(argv), argv)


if __name__ == "__main__":
    raise SystemExit(main())
