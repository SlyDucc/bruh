"""Stage 4 step-up building evolution in the material world (ADR 0013)."""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.scenarios.evaluation import building as building_eval
from evolutionary_neural_networks.scenarios.evaluation.building import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.building import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.building import train_step as _train_step
from evolutionary_neural_networks.scenarios.runner.building_cli import format_building_row, parse_building_args
from evolutionary_neural_networks.scenarios.runner.stage_cli import run_cli
from evolutionary_neural_networks.scenarios.runner.stage_runner import StageSpec
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

DEFINITION = STAGES["stage4_stepup"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 4 evolution command line."""
    return parse_building_args(
        argparse.ArgumentParser(description=__doc__),
        argv,
        DEFINITION,
        out_dir=Path("runs/stage4-stepup-h2"),
        dimension="--ledge-height",
        choices=(2, 3),
    )


def _setup(args):
    return building_eval.setup(args, compile_catalog(), building_eval.STEP_UP)


def _format_row(row: dict) -> str:
    details = (
        f"placed={row['train_placed_in_apron_mean']:.2f} standing={row['train_step_standing_frac']:.2f} "
        f"reached={row['train_reached_ledge_frac']:.2f}"
    )
    return format_building_row(row, details)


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
