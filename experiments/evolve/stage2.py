"""Stage 2 tests lifetime food learning, with the original shift benchmark available for comparison."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from evolutionary_neural_networks.scenarios.evaluation import stage2 as stage2_eval
from evolutionary_neural_networks.scenarios.evaluation.lifetime import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.lifetime import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.lifetime import finalize as _finalize
from evolutionary_neural_networks.scenarios.evaluation.lifetime import format_row as _format_row
from evolutionary_neural_networks.scenarios.evaluation.lifetime import setup as _setup
from evolutionary_neural_networks.scenarios.evaluation.lifetime import train_step as _train_step
from evolutionary_neural_networks.scenarios.runner.stage_cli import (
    add_brain_option_args,
    add_common_stage_args,
    check_brain_options,
    check_stage_args,
    run_cli,
)
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    RunOptions,
    StageSpec,
)
from evolutionary_neural_networks.scenarios.stages import CLASSIC_STEPS, STAGES
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

DEFINITION = STAGES["stage2"]


def _check_growth(p, args):
    if args.growth_patience < 1:
        p.error("--growth-patience must be positive")
    if args.curriculum == "classic" and (args.auto_grow or args.scale_connections or args.sparse_synapses):
        p.error("adaptive capacity and sparse rollouts require --curriculum lifetime")


def _add_selection_args(p):
    p.add_argument(
        "--finalists",
        type=int,
        default=0,
        help="score this many of the best genomes again on new worlds and breed only from them (0 disables)",
    )
    p.add_argument("--finalist-seeds", type=int, help="new worlds for each finalist (default: 8 with --finalists)")
    p.add_argument(
        "--holdout-seeds", type=int, default=0, help="holdout worlds for the best checkpoint and the last champion"
    )


def _check_selection(p, args):
    if args.finalist_seeds is None:
        args.finalist_seeds = 8 if args.finalists else 0
    if args.holdout_seeds < 0:
        p.error("--holdout-seeds must be 0 or more")
    if args.curriculum == "classic" and (args.finalists or args.finalist_seeds or args.holdout_seeds):
        p.error("--finalists, --finalist-seeds and --holdout-seeds require --curriculum lifetime")
    if (args.finalists == 0) != (args.finalist_seeds == 0) or args.finalist_seeds < 0:
        p.error("--finalists and --finalist-seeds must both be positive, or both 0")
    if args.finalists and (not args.elites <= args.finalists <= args.pop or args.finalists % args.agents_per_world):
        p.error("--finalists must be a multiple of --agents-per-world from --elites to --pop")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 2 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        DEFINITION.defaults,
        out_dir=Path("runs/stage2"),
        after_steps=(lambda parser: parser.add_argument("--pre-weight", type=float, default=0.25),),
    )
    p.add_argument(
        "--curriculum",
        choices=("lifetime", "classic"),
        help="classic runs the original single shift and learning-off comparison",
    )
    p.add_argument(
        "--auto-grow",
        action="store_true",
        help="add 50%% more hidden slots and two residual layers after 80%% of agents reach 90%% occupancy",
    )
    p.add_argument("--growth-patience", type=int, default=10, help="consecutive saturated generations before growth")
    p.add_argument(
        "--scale-connections", action="store_true", help="scale connection edits above 64 active hidden neurons"
    )
    p.add_argument("--sparse-synapses", action="store_true", help="pack floating-point synapses for lifetime rollouts")
    p.add_argument("--color-periods", type=int)
    p.add_argument(
        "--meal-rest", type=int, help="steps an agent cannot act after a meal; 0 leaves it in place and free to act"
    )
    p.add_argument("--forage-steps", type=int, default=1200)
    p.add_argument("--forage-weight", type=float, default=0.25)
    p.add_argument("--vision-rays", action="store_true")
    p.add_argument("--vision-range", type=int, default=24)
    p.add_argument("--eat-cost", type=float)
    add_brain_option_args(p)
    _add_selection_args(p)
    p.set_defaults(steps=None)  # The curriculum decides.
    args = p.parse_args(argv)
    _check_growth(p, args)
    if args.curriculum == "classic":
        args.meal_rest = 0  # Unused there. Another value would refuse to resume older classic populations.
    check_brain_options(p, args)
    if args.steps is None:
        args.steps = DEFINITION.defaults["steps"] if args.curriculum == "lifetime" else CLASSIC_STEPS
    if args.vision_range < 1 or (args.eat_cost is not None and (not math.isfinite(args.eat_cost) or args.eat_cost < 0)):
        p.error("use a positive vision range and a finite nonnegative eating cost")
    if args.smoke:
        vars(args).update(DEFINITION.smoke)
        if args.curriculum == "lifetime":
            args.color_periods, args.meal_rest, args.forage_steps, args.steps = 4, 2, 20, 160
        if args.finalists:
            args.finalists, args.finalist_seeds = 4, 2
        args.holdout_seeds = min(args.holdout_seeds, 2)
    check_stage_args(p, args)
    _check_selection(p, args)
    if args.curriculum == "lifetime":
        if not 2 <= args.color_periods <= args.steps // 2 or args.forage_steps < 1:
            p.error("use at least two color periods, two steps per period and one foraging step")
        if not 0 <= args.meal_rest < args.steps // (2 * args.color_periods):
            p.error("--meal-rest must be 0 or more and shorter than the shortest color period")
        if not math.isfinite(args.forage_weight) or args.forage_weight <= 0:
            p.error("--forage-weight must be finite and positive")
    return args


def _classic_setup(args: RunOptions):
    return stage2_eval.setup(args, compile_catalog())


def _classic_format_row(row: dict) -> str:
    eval_bit = (
        f" eval_post={row['eval_post_plastic']:.2f} eval_ko={row['eval_post_knockout']:.2f}"
        if "eval_post_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s pre={row['pre_food_mean']:.2f} post={row['post_food_mean']:.2f} "
        f"best={row['post_food_best']:.2f} fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} "
        f"hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} cap={row['hidden_near_cap_frac']:.2f} "
        f"syn={row['synapses_mean']:.1f}/{row['synapses_max']:.0f}{eval_bit}"
    )


STAGE = StageSpec(
    name=DEFINITION.id,
    setup=_setup,
    train_step=_train_step,
    evaluate_best=_evaluate_best,
    format_row=_format_row,
    build_summary=_build_summary,
    finalize=_finalize,
)


def main(argv: list[str] | None = None) -> int:
    """Run Stage 2 evolution and return 0."""
    args = parse_args(argv)
    if args.curriculum == "lifetime":
        return run_cli(STAGE, args, argv)
    classic = StageSpec(
        name=DEFINITION.id,
        setup=_classic_setup,
        train_step=stage2_eval.train_step,
        evaluate_best=stage2_eval.evaluate_best,
        format_row=_classic_format_row,
        build_summary=stage2_eval.build_summary,
    )
    return run_cli(classic, args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
