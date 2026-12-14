"""Stage 4 step-up building evolution in the material world (ADR 0013)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios import building_eval
from evolutionary_neural_networks.scenarios.building_eval import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.building_eval import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.building_eval import train_step as _train_step
from evolutionary_neural_networks.scenarios.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_runner import add_common_stage_args, run_stage_loop, write_summary

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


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
    return building_eval.setup(args, compile_catalog(CATALOG_DIR), building_eval.STEP_UP)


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


def main(argv: list[str] | None = None) -> int:
    """Run Stage 4 evolution and return 0."""
    args = parse_args(argv)
    started = time.perf_counter()
    environment = capture_run_environment(argv)
    ctx = _setup(args)
    result = run_stage_loop(
        args=args,
        brain_cfg=ctx.brain_cfg,
        mutate_fn=ctx.mutate,
        genomes=ctx.genomes,
        out_dir=ctx.out_dir,
        started=started,
        train_step=lambda gen, g: _train_step(ctx, gen, g),
        evaluate_best=lambda gen, best, g: _evaluate_best(ctx, gen, best, g),
        format_row=_format_row,
        h_max=ctx.h_max,
    )
    summary, line = _build_summary(ctx, result, started)
    print(line)
    summary["manifest"] = complete_run_manifest(environment, args, ctx.brain_cfg)
    write_summary(ctx.out_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
