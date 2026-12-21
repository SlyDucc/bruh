"""Stage 3 tool/terrain-use evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on solo rotated depth-task worlds. Fitness is food plus a tiny survival
tie-breaker over balanced-orientation train seeds; no material-named shaping. Held-out eval verifies the causal
chain (dug berm, flooded terrace, irrigated growth) on every seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.evaluation import stage3 as stage3_eval
from evolutionary_neural_networks.scenarios.evaluation.stage3 import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.stage3 import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.stage3 import train_step as _train_step
from evolutionary_neural_networks.scenarios.runner.stage_cli import add_common_stage_args, run_cli
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    RunOptions,
    StageSpec,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 3 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        pop=64,
        agents_per_world=1,
        eval_seeds=8,
        steps=500,
        physics_ticks=4,
        survival_weight=0.005,
        grid=[16, 10, 16],
        gens=200,
        out_dir=Path("runs/stage3"),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 4, 1, 2
        args.seeds, args.eval_seeds, args.eval_every = 2, 2, 1
        args.steps, args.gens, args.grid = 20, 2, [12, 8, 12]
        args.physics_ticks = 1
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if args.agents_per_world != 1:
        p.error("Stage 3 is solo-only: --agents-per-world must be 1")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop; --seeds/--eval-seeds/--eval-every/--gens/--steps must be 1 or more")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    return args


def _setup(args: RunOptions):
    """Build Stage 3 brain/evaluator/baselines and the starting population."""
    return stage3_eval.setup(args, compile_catalog())


def _format_row(row: dict) -> str:
    """Render one Stage 3 history row as its per-generation print line."""
    eval_bit = (
        f" eval={row['eval_food_plastic']:.2f}/{row['eval_chain_frac']:.2f}/{row['eval_food_knockout']:.2f}"
        if "eval_food_plastic" in row
        else ""
    )
    return (
        f"gen {row['gen']} t={row['elapsed_s']:.1f}s food={row['food_mean']:.2f} best={row['food_best']:.2f} "
        f"fit={row['fitness_mean']:.2f} alive={row['alive_frac']:.3f} berm={row['train_berm_dug_frac']:.2f} "
        f"water={row['train_water_frac']:.2f} chain={row['train_chain_frac']:.2f} "
        f"hid={row['hidden_mean']:.1f}/{row['hidden_max']:.0f} "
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
    """Run Stage 3 evolution and return 0."""
    return run_cli(STAGE, parse_args(argv), argv)


if __name__ == "__main__":
    raise SystemExit(main())
