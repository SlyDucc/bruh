"""Stage 1 foraging evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on seeded ecosystem worlds.
Fitness per genome is mean episode food energy gain plus a survival term, reduced
over the train seeds. The population splits into consecutive groups
of `--agents-per-world` genomes sharing one world per train seed, so
every genome sees the same seed set, cells, and spawns per seed.
`--selection memory` turns on the ADR 0026 rules: rank scores, a
fitness memory for elites, random groups and spawn slots, and a
holdout score that selection never reads.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.environments import (
    DEFAULT_ENVIRONMENT,
    ENVIRONMENTS,
    REGION_SIDE,
    SPAWN_LAYOUTS,
    EnvironmentMix,
)
from evolutionary_neural_networks.scenarios.evaluation import foraging as foraging_eval
from evolutionary_neural_networks.scenarios.evaluation.competitive import DEFAULT_EVAL_MODE, EVAL_MODES
from evolutionary_neural_networks.scenarios.evaluation.foraging import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.foraging import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.foraging import finalize as _finalize
from evolutionary_neural_networks.scenarios.evaluation.foraging import train_step as _train_step
from evolutionary_neural_networks.scenarios.evolution.selection import (
    DEFAULT_LCB_WEIGHT,
    DEFAULT_SELECTION,
    SELECTION_MODES,
)
from evolutionary_neural_networks.scenarios.runner import stage1_defaults as sizes
from evolutionary_neural_networks.scenarios.runner.stage_cli import (
    add_brain_option_args,
    add_common_stage_args,
    check_brain_options,
    run_cli,
)
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    RunOptions,
    StageSpec,
)


def _add_environment_args(p: argparse.ArgumentParser) -> None:
    """Add the ADR 0024 world flags: environment mix, patchwork regions, and spawn layout."""
    p.add_argument(
        "--environment",
        default=DEFAULT_ENVIRONMENT,
        help=f"environment type or comma list that seeds cycle through; choices: {', '.join(sorted(ENVIRONMENTS))}",
    )
    p.add_argument("--region-side", type=int, default=REGION_SIDE, help="patchwork region width in cells")
    p.add_argument("--region-biomes", default="", help="comma list of biomes for patchwork regions (default: all)")
    p.add_argument(
        "--spawn", choices=SPAWN_LAYOUTS, default="spread", help="spread agents over the map or start them together"
    )


MEMORY_HOLDOUT_SEEDS = sizes.MEMORY_HOLDOUT_SEEDS


def _add_selection_args(p: argparse.ArgumentParser) -> None:
    """Add the ADR 0026 selection, holdout, knockout, and shared-world validation flags."""
    p.add_argument(
        "--selection",
        choices=SELECTION_MODES,
        default=DEFAULT_SELECTION,
        help="generation: the fitness of each generation decides; "
        "memory: rank scores, a fitness memory for elites, and random placement (ADR 0026)",
    )
    p.add_argument(
        "--lcb-weight",
        type=float,
        default=DEFAULT_LCB_WEIGHT,
        help="uncertainty penalty mean - w/sqrt(count) for memory selection (0 disables; default: %(default)s)",
    )
    p.add_argument(
        "--holdout-seeds",
        type=int,
        default=None,
        help="holdout worlds evaluated once on the winning checkpoint after selection ends "
        f"(default: {MEMORY_HOLDOUT_SEEDS} with --selection memory, else 0)",
    )
    p.add_argument(
        "--holdout-every-eval",
        action="store_true",
        help="score holdout worlds on every fresh validation checkpoint instead of only after selection ends",
    )
    p.add_argument(
        "--with-knockout",
        action="store_true",
        dest="run_knockout",
        help="also run learning-off knockout controls during validation and holdout (required for stage1_pass)",
    )
    p.add_argument(
        "--eval-mode",
        choices=EVAL_MODES,
        default=DEFAULT_EVAL_MODE,
        help="clone: tile the candidate across groups; shared: validate all genomes together in one world per seed",
    )
    p.add_argument(
        "--eval-grid",
        nargs=3,
        type=int,
        default=None,
        metavar=("X", "Y", "Z"),
        help="grid size for shared-world validation (default: same as --grid)",
    )


def _add_vision_args(p: argparse.ArgumentParser) -> None:
    """Add opt-in foveated raycast vision and evolvable multi-channel retina flags (#294)."""
    p.add_argument(
        "--vision-rays",
        action="store_true",
        help="replace far 3x3x3 pooled blocks with 27 foveated forward rays",
    )
    p.add_argument("--vision-range", type=int, default=24, help="ray length in cells when --vision-rays is set")
    p.add_argument(
        "--retina-channels", type=int, default=2, help="maximum learned retinal output channels per sensed cell"
    )
    p.add_argument(
        "--evolve-retina",
        action="store_true",
        help="evolve active retinal channel count and per-channel plasticity",
    )
    p.add_argument(
        "--retina-init-channels",
        type=int,
        default=2,
        help="starting active retinal channels when --evolve-retina is set",
    )
    p.add_argument(
        "--salience-far-heads",
        type=int,
        default=0,
        help="far-field Optic-Tectum WTA salience attention heads (0 disables)",
    )
    p.add_argument(
        "--salience-near-heads",
        type=int,
        default=0,
        help="near-field Optic-Tectum WTA salience attention heads (0 disables)",
    )
    p.add_argument(
        "--salience-far-rays",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="treat far salience slots as hit-gated rays (default: matches --vision-rays when salience is enabled)",
    )


def _add_curriculum_args(p: argparse.ArgumentParser) -> None:
    """Add opt-in Stage 1 curriculum flags (`--init-conns` and `--eat-cost`)."""
    p.add_argument(
        "--init-conns",
        type=int,
        default=16,
        help="initial random input->output synapses per newborn genome (default: %(default)s)",
    )
    p.add_argument(
        "--eat-cost",
        type=float,
        default=None,
        help="override BodyConfig.eat_cost energy per eat attempt (default: ADR 0028 BodyConfig default)",
    )


def _validate_curriculum_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate `--init-conns` and `--eat-cost` flags."""
    if args.init_conns < 1:
        p.error("--init-conns must be 1 or more")
    if args.eat_cost is not None and (not math.isfinite(args.eat_cost) or args.eat_cost < 0.0):
        p.error("--eat-cost must be finite and 0 or more")


def _validate_vision_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate `--vision-*`, `--*retina*`, and `--salience-*` flags."""
    if args.vision_range < 1:
        p.error("--vision-range must be 1 or more")
    if args.retina_channels < 1 or args.retina_init_channels < 1:
        p.error("--retina-channels and --retina-init-channels must be 1 or more")
    if args.evolve_retina and args.retina_init_channels > args.retina_channels:
        p.error("--retina-init-channels must be at most --retina-channels")
    if args.salience_far_heads < 0 or args.salience_near_heads < 0:
        p.error("--salience-far-heads and --salience-near-heads must be 0 or more")
    has_salience = args.salience_far_heads > 0 or args.salience_near_heads > 0
    if args.evolve_retina and has_salience:
        p.error("--salience-far-heads and --salience-near-heads cannot be combined with --evolve-retina")
    if args.salience_far_rays is None:
        args.salience_far_rays = bool(args.vision_rays) if has_salience else True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 1 evolution command line."""
    p = argparse.ArgumentParser(description=__doc__)
    add_common_stage_args(
        p,
        pop=sizes.POP,
        agents_per_world=sizes.AGENTS_PER_WORLD,
        elites=sizes.ELITES,
        seeds=sizes.SEEDS,
        eval_seeds=sizes.EVAL_SEEDS,
        steps=sizes.STEPS,
        physics_ticks=sizes.PHYSICS_TICKS,
        survival_weight=0.05,
        survival_position="after_seed",
        grid=list(sizes.GRID),
        gens=60,
        init_genome=True,
        out_dir=Path("runs/stage1"),
        after_physics=(
            _add_environment_args,
            _add_selection_args,
            _add_vision_args,
            _add_curriculum_args,
            add_brain_option_args,
        ),
    )
    p.set_defaults(food_metric="food_energy_gain")
    args = p.parse_args(argv)
    if args.smoke:
        args.pop, args.agents_per_world, args.elites = 8, 4, 2
        args.seeds, args.eval_seeds, args.eval_every = 1, 1, 1
        args.steps, args.gens, args.grid = 20, 2, [8, 8, 8]
        args.physics_ticks = 1
    if args.holdout_seeds is None:
        memory_default = 1 if args.smoke else MEMORY_HOLDOUT_SEEDS
        args.holdout_seeds = memory_default if args.selection == "memory" else 0
    if args.holdout_seeds < 0:
        p.error("--holdout-seeds must be 0 or more")
    if not math.isfinite(args.lcb_weight) or args.lcb_weight < 0.0:
        p.error("--lcb-weight must be finite and 0 or more")
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        p.error("--pop must be a positive multiple of --agents-per-world")
    try:
        EnvironmentMix.from_options(args.environment, args.region_side, args.region_biomes)
    except ValueError as err:
        p.error(str(err))
    if not 1 <= args.elites <= args.pop:
        p.error("--elites must be from 1 to --pop")
    if args.seeds < 1 or args.eval_seeds < 1 or args.eval_every < 1 or args.gens < 1 or args.steps < 1:
        p.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
    if args.eval_grid is not None and any(dim < 4 or dim % 2 for dim in args.eval_grid):
        p.error("--eval-grid dimensions must be even and at least 4")
    _validate_vision_args(p, args)
    _validate_curriculum_args(p, args)
    check_brain_options(p, args)
    return args


def _setup(args: RunOptions):
    """Build the Stage 1 brain, evaluator, baselines, and starting population."""
    return foraging_eval.setup(args, compile_catalog())


_OPTIONAL_ROW_FIELDS = (
    ("retina_mean", "ret_mean", ".1f"),
    ("retina_max", "ret_max", ".0f"),
    ("elite_scores_mean", "elite_scores", ".1f"),
    ("elite_age_max", "elite_age", "d"),
    ("train_s", "train_s", ".1f"),
    ("train_steps_frac", "train_steps", ".2f"),
    ("eval_food_plastic", "eval_plastic", ".3f"),
    ("eval_food_knockout", "eval_knockout", ".3f"),
    ("eval_competitive_rank", "eval_rank", ".3f"),
    ("eval_pop_food_mean", "eval_pop_mean", ".3f"),
    ("holdout_food_plastic", "holdout_plastic", ".3f"),
    ("holdout_food_knockout", "holdout_knockout", ".3f"),
    ("validation_s", "validation_s", ".1f"),
    ("holdout_s", "holdout_s", ".1f"),
)


def _format_row(row: dict) -> str:
    """Render one Stage 1 history row as its per-generation print line."""
    return (
        f"gen {row['gen']} elapsed={row['elapsed_s']:.1f}s food_mean={row['food_mean']:.3f} "
        f"food_best={row['food_best']:.3f} fitness_mean={row['fitness_mean']:.3f} "
        f"alive_frac={row['alive_frac']:.3f} hidden_mean={row['hidden_mean']:.1f} "
        f"hidden_max={row['hidden_max']:.0f} near_cap={row['hidden_near_cap_frac']:.2f} "
        f"syn_mean={row['synapses_mean']:.1f} syn_max={row['synapses_max']:.0f}"
        + "".join(f" {label}={row[key]:{spec}}" for key, label, spec in _OPTIONAL_ROW_FIELDS if key in row)
    )


STAGE = StageSpec(
    setup=_setup,
    train_step=_train_step,
    evaluate_best=_evaluate_best,
    format_row=_format_row,
    build_summary=_build_summary,
    selection_modes=SELECTION_MODES,
    finalize=_finalize,
)


def main(argv: list[str] | None = None) -> int:
    """Run Stage 1 evolution and return 0."""
    return run_cli(STAGE, parse_args(argv), argv)


if __name__ == "__main__":
    raise SystemExit(main())
