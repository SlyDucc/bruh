"""Stage 2 forage-under-change evolution in the material world (ADR 0013).

Fitness per genome is mean post-shift food plus weighted pre-shift food and survival over balanced-polarity
train seeds. The population splits into groups of `--agents-per-world` genomes sharing one world per seed.
Optional `--init-genome` warm-starts slot 0 from a saved genome (Stage 1 best) with mutated children.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios import stage2_eval
from evolutionary_neural_networks.scenarios.stage2_eval import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.stage2_eval import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.stage2_eval import train_step as _train_step
from evolutionary_neural_networks.scenarios.stage_cli import add_common_stage_args, run_cli
from evolutionary_neural_networks.scenarios.stage_runner import (
    RunOptions,
    StageSpec,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 2 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        pop=64,
        agents_per_world=4,
        eval_seeds=8,
        steps=400,
        physics_ticks=4,
        survival_weight=0.005,
        grid=[20, 10, 20],
        gens=150,
        out_dir=Path("runs/stage2"),
        after_steps=(lambda parser: parser.add_argument("--pre-weight", type=float, default=0.25),),
    )
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 8, 4, 2
        args.seeds, args.eval_seeds, args.eval_every = 2, 2, 1
        args.steps, args.gens, args.grid = 20, 2, [8, 8, 8]
        args.physics_ticks = 1  # ticks unroll into the graph; keep the CPU smoke under 60 s
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    return args


def _setup(args: RunOptions):
    """Build Stage 2 brain/evaluator/baselines and the starting population."""
    return stage2_eval.setup(args, compile_catalog())


def _format_row(row: dict) -> str:
    """Render one Stage 2 history row as its per-generation print line."""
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
    setup=_setup,
    train_step=_train_step,
    evaluate_best=_evaluate_best,
    format_row=_format_row,
    build_summary=_build_summary,
)


def main(argv: list[str] | None = None) -> int:
    """Run Stage 2 evolution and return 0."""
    return run_cli(STAGE, parse_args(argv), argv)


if __name__ == "__main__":
    raise SystemExit(main())
