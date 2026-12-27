"""Stage 4 step-up building evolution in the material world (ADR 0013)."""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.scenarios.evaluation import building as building_eval
from evolutionary_neural_networks.scenarios.evaluation.building import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.building import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.building import train_step as _train_step
from evolutionary_neural_networks.scenarios.runner.stage_cli import add_common_stage_args, check_stage_args, run_cli
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    StageSpec,
)
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

DEFINITION = STAGES["stage4_stepup"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 4 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        DEFINITION.defaults,
        out_dir=Path("runs/stage4-stepup-h2"),
        after_physics=(
            lambda parser: parser.add_argument("--inventory-size", type=int),
            lambda parser: parser.add_argument("--ledge-height", type=int, choices=(2, 3)),
            lambda parser: parser.add_argument("--bricks", type=int),
            lambda parser: parser.add_argument("--mix-fresh-frac", type=float),
        ),
    )
    args = p.parse_args(argv)
    if args.smoke:
        vars(args).update(DEFINITION.smoke)
        args.out_dir = args.out_dir.with_name(args.out_dir.name + DEFINITION.smoke_suffix)
    check_stage_args(p, args, solo_stage="Stage 4")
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
    name=DEFINITION.id,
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
