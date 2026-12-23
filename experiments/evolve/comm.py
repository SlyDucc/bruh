"""Stage C1 communication evolution. Listener mode: plastic listener
with a fixed scout; coev: one clone genome for both roles. Selection on validation seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.evaluation import comm as comm_eval
from evolutionary_neural_networks.scenarios.evaluation.comm import MAX_WORLDS
from evolutionary_neural_networks.scenarios.evaluation.comm import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.comm import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.comm import train_step as _train_step
from evolutionary_neural_networks.scenarios.runner.stage_cli import add_common_stage_args, run_cli
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    RunOptions,
    StageSpec,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage C1 evolution command line."""
    p = argparse.ArgumentParser(description="Stage C1 communication evolution.")
    add_common_stage_args(
        p,
        agents_per_world=None,
        steps=60,
        steps_help="steps per trial",
        physics_ticks=1,
        mut_std=0.06,
        survival_weight=0.005,
        out_dir=None,
        smoke_help="tiny CPU check",
        before_pop=(lambda parser: parser.add_argument("--mode", choices=("listener", "coev"), default="listener"),),
        before_eval_seeds=(lambda parser: parser.add_argument("--val-seeds", type=int, default=8),),
        after_steps=(
            lambda parser: parser.add_argument("--trials", type=int, default=6),
            lambda parser: parser.add_argument(
                "--choice-weight",
                type=float,
                default=20.0,
                help="fitness for each trial whose first chamber entry is correct; one fruit gives 60",
            ),
        ),
        after_physics=(lambda parser: parser.add_argument("--mix-fresh-frac", type=float, default=0.5),),
    )
    args = p.parse_args(argv)
    if args.out_dir is None:
        name = "comm-c1a-listener" if args.mode == "listener" else "comm-c1b-coev"
        args.out_dir = Path("runs") / name
    if args.smoke:
        args.pop, args.elites, args.seeds, args.val_seeds, args.eval_seeds, args.eval_every = 4, 2, 2, 2, 2, 1
        args.steps, args.trials, args.gens, args.grid = 20, 2, 2, [14, 10, 14]
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "-smoke")
    counts_ok = min(args.seeds, args.val_seeds, args.eval_seeds, args.eval_every, args.gens, args.steps, args.trials)
    if args.pop < 1 or not 1 <= args.elites <= args.pop or counts_ok < 1 or not 0.0 <= args.mix_fresh_frac <= 1.0:
        p.error("--pop/--elites/counts/--mix-fresh-frac out of range")
    if args.seeds * args.pop > MAX_WORLDS or max(args.val_seeds, args.eval_seeds) > MAX_WORLDS:
        p.error("--seeds * --pop and eval seeds must fit the 256-world launch cap")
    return args


def _setup(args: RunOptions):
    return comm_eval.setup(args, compile_catalog())


def _format_row(row: dict) -> str:
    val_bit = f" val={row['val_food_active']:.2f}/{row['val_food_knockout']:.2f}" if "val_food_active" in row else ""
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f}{val_bit}"
    )


STAGE = StageSpec(
    setup=_setup,
    train_step=_train_step,
    evaluate_best=_evaluate_best,
    format_row=_format_row,
    build_summary=_build_summary,
    n_out=14,
)


def main(argv: list[str] | None = None) -> int:
    """Run Stage C1 evolution and return 0."""
    return run_cli(STAGE, parse_args(argv), argv)


if __name__ == "__main__":
    raise SystemExit(main())
