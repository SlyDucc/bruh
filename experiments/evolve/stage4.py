"""Stage 4 building evolution in the material world (ADR 0013).

Fitness is food plus survival; held-out eval compares placing allowed, denied, and plasticity off.
"""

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

DEFINITION = STAGES["stage4"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 4 evolution command line."""
    return parse_building_args(
        argparse.ArgumentParser(description=__doc__),
        argv,
        DEFINITION,
        out_dir=Path("runs/stage4"),
        dimension="--breach-width",
        choices=(1, 2),
    )


def _setup(args):
    return building_eval.setup(args, compile_catalog(), building_eval.DAM)


def _format_row(row: dict) -> str:
    details = (
        f"placed={row['train_placed_mean']:.2f} dam={row['train_dam_standing_frac']:.2f} "
        f"water={row['train_water_retained_frac']:.2f}"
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
