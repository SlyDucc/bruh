"""Stage 1 foraging evolution in the material world (ADR 0013).

Evolves plastic `GrowingBrain` genomes on seeded ecosystem worlds.
By default, fitness is mean food energy gain plus a survival term over the training seeds.
With `--food-weight 0`, fitness rewards the fraction of each episode alive, even without food.
Groups of `--agents-per-world` genomes share one world per training seed.
`--selection memory` shuffles groups and spawn slots, ranks genomes on each seed,
and remembers elite scores across generations (ADR 0026). Holdout scores never affect selection.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.environments import (
    ENVIRONMENTS,
    SPAWN_LAYOUTS,
    EnvironmentMix,
)
from evolutionary_neural_networks.scenarios.evaluation import foraging as foraging_eval
from evolutionary_neural_networks.scenarios.evaluation.competitive import DEFAULT_EVAL_MODE, EVAL_MODES
from evolutionary_neural_networks.scenarios.evaluation.foraging import build_summary as _build_summary
from evolutionary_neural_networks.scenarios.evaluation.foraging import evaluate_best as _evaluate_best
from evolutionary_neural_networks.scenarios.evaluation.foraging import finalize as _finalize
from evolutionary_neural_networks.scenarios.evaluation.foraging import train_step as _train_step
from evolutionary_neural_networks.scenarios.evolution.paired_race import (
    DEFAULT_CHAMP_SE_GATE,
    DEFAULT_MIN_SWAP_WORLDS,
    FAST_SWAP_WORLDS,
)
from evolutionary_neural_networks.scenarios.evolution.selection import (
    DEFAULT_LCB_WEIGHT,
    DEFAULT_SELECTION,
    SELECTION_MODES,
)
from evolutionary_neural_networks.scenarios.runner.stage1_defaults import MEMORY_HOLDOUT_SEEDS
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
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

DEFINITION = STAGES["stage1"]


def _add_environment_args(p: argparse.ArgumentParser) -> None:
    """Add the ADR 0024 world flags: environment mix, patchwork regions, and spawn layout."""
    p.add_argument(
        "--environment",
        help=f"environment type or comma list that seeds cycle through; choices: {', '.join(sorted(ENVIRONMENTS))}",
    )
    p.add_argument("--region-side", type=int, help="patchwork region width in cells")
    p.add_argument("--region-biomes", help="comma list of biomes for patchwork regions (default: all)")
    p.add_argument("--spawn", choices=SPAWN_LAYOUTS, help="spread, cluster or sample distinct safe starting cells")
    p.add_argument(
        "--extra-food-density",
        type=float,
        default=0.0,
        help="extra dry-ground food cells per interior column added after each biome builds (0 disables)",
    )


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


def _add_race_args(p: argparse.ArgumentParser) -> None:
    """Add opt-in unbiased fresh-world paired finalist racing and checkpoint metric flags."""
    p.add_argument(
        "--finalists",
        type=int,
        default=0,
        help="fresh-world paired race size (elites + top children); 0 disables",
    )
    p.add_argument(
        "--finalist-seeds",
        type=int,
        default=0,
        help="fresh worlds per generation used only to compare finalists without screen bias",
    )
    p.add_argument(
        "--paired-gate",
        action="store_true",
        help="apply the cumulative paired-SE champion gate directly to the single training rollout (no screen pass)",
    )
    p.add_argument(
        "--champ-se-gate",
        type=float,
        default=DEFAULT_CHAMP_SE_GATE,
        help="cumulative paired t threshold required to replace slot 0 (default: %(default)s)",
    )
    p.add_argument(
        "--min-swap-worlds",
        type=int,
        default=DEFAULT_MIN_SWAP_WORLDS,
        help=f"paired worlds a challenger needs to replace slot 0; it needs only {FAST_SWAP_WORLDS}, or one generation "
        "of worlds if that is more, when its t is above both 4.5 and --champ-se-gate + 2 (default: %(default)s)",
    )
    p.add_argument(
        "--checkpoint-metric",
        choices=("food", "alive"),
        help="metric used to rank validation checkpoints (default: alive for memory selection with "
        "--food-weight 0, food otherwise)",
    )
    p.add_argument(
        "--eval-groups",
        type=int,
        default=None,
        help="world groups per seed during clone validation/holdout (default: pop/agents_per_world; 1 is faster)",
    )
    p.add_argument(
        "--skip-baselines",
        action="store_true",
        help="skip random/blind/reactive startup baselines (cannot be combined with --with-knockout)",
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
    p.add_argument(
        "--init-conns",
        type=int,
        default=None,
        help="initial motor links per newborn genome (default: 16, or all links with --plastic-layers)",
    )
    p.add_argument(
        "--eat-cost",
        type=float,
        default=None,
        help="override BodyConfig.eat_cost energy per eat attempt (default: ADR 0028 BodyConfig default)",
    )
    p.add_argument(
        "--initial-energy",
        type=float,
        default=None,
        help="override BodyConfig.initial_energy starting energy (default: BodyConfig default)",
    )
    p.add_argument(
        "--food-weight",
        type=float,
        default=1.0,
        help="weight on food energy gain (memory accepts 0 or 1). With 0, every step alive counts, even without food",
    )
    p.add_argument(
        "--neuron-cost",
        type=float,
        default=0.0,
        help="fitness cost subtracted per active hidden neuron in Stage 1 (default: 0)",
    )
    p.add_argument("--mut-add-conn", type=float, default=None, help="override BrainConfig.mut_add_conn")
    p.add_argument("--mut-del-conn", type=float, default=None, help="override BrainConfig.mut_del_conn")
    p.add_argument("--mut-add-neuron", type=float, default=None, help="override BrainConfig.mut_add_neuron")
    p.add_argument("--mut-del-neuron", type=float, default=None, help="override BrainConfig.mut_del_neuron")


def _validate_curriculum_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.init_conns is None and not (args.init_genome or args.resume_population or args.init_population):
        args.init_conns = matter_brain_config(plastic_layers=bool(args.plastic_layers)).init_conns
    if args.init_conns is not None and args.init_conns < 1:
        p.error("--init-conns must be 1 or more")
    if args.eat_cost is not None and (not math.isfinite(args.eat_cost) or args.eat_cost < 0.0):
        p.error("--eat-cost must be finite and 0 or more")
    if args.initial_energy is not None and (not math.isfinite(args.initial_energy) or args.initial_energy <= 0.0):
        p.error("--initial-energy must be finite and greater than 0")
    if not math.isfinite(args.food_weight) or args.food_weight < 0.0:
        p.error("--food-weight must be finite and 0 or more")
    if not math.isfinite(args.neuron_cost) or args.neuron_cost < 0.0:
        p.error("--neuron-cost must be finite and 0 or more")
    if args.selection == "memory" and (args.food_weight not in (0.0, 1.0) or args.neuron_cost != 0.0):
        p.error("--food-weight values other than 0 or 1 and nonzero --neuron-cost require --selection generation")
    survival_only = args.selection == "memory" and args.food_weight == 0.0
    if survival_only and (not math.isfinite(args.survival_weight) or args.survival_weight <= 0.0):
        p.error("--survival-weight must be finite and greater than 0 with --selection memory and --food-weight 0")
    if args.checkpoint_metric is None:
        args.checkpoint_metric = "alive" if survival_only else "food"
    for name in ("mut_add_conn", "mut_del_conn", "mut_add_neuron", "mut_del_neuron"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or not 0.0 <= value <= 1.0):
            p.error(f"--{name.replace('_', '-')} must be between 0 and 1")


def _validate_race_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.finalists < 0 or args.finalist_seeds < 0:
        p.error("--finalists and --finalist-seeds must be 0 or more")
    if (args.finalists > 0) != (args.finalist_seeds > 0):
        p.error("--finalists and --finalist-seeds must both be set to enable paired racing")
    if args.paired_gate and args.finalists > 0:
        p.error("--paired-gate cannot be combined with --finalists")
    if args.paired_gate and args.selection != "generation":
        p.error("--paired-gate requires --selection generation")
    if args.paired_gate and args.pop <= args.elites:
        p.error("--paired-gate requires --pop greater than --elites")
    if (args.paired_gate or args.finalists > 0) and args.resume_population is not None:
        p.error("--paired-gate and --finalists do not support --resume-population; use --init-population instead")
    if args.finalists > 0:
        if args.selection != "generation":
            p.error("--finalists requires --selection generation")
        if args.finalists <= args.elites or args.finalists > args.pop:
            p.error("--finalists must be greater than --elites and at most --pop")
        if args.finalists % args.agents_per_world:
            p.error("--finalists must be a multiple of --agents-per-world")
    worlds, flag = (args.seeds, "--seeds") if args.paired_gate else (args.finalist_seeds, "--finalist-seeds")
    minimum = min(args.min_swap_worlds, FAST_SWAP_WORLDS)
    if args.elites == 1 and 0 < worlds < minimum:
        p.error(f"with --elites 1 a challenger has only one generation to win. Use {flag} {minimum} or more")
    _validate_eval_args(p, args)


def _validate_eval_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.min_swap_worlds < 1:
        p.error("--min-swap-worlds must be 1 or more")
    if not math.isfinite(args.champ_se_gate) or args.champ_se_gate < 0.0:
        p.error("--champ-se-gate must be finite and 0 or more")
    if args.eval_groups is not None and args.eval_groups < 1:
        p.error("--eval-groups must be 1 or more")
    if args.skip_baselines and args.run_knockout:
        p.error("--skip-baselines cannot be combined with --with-knockout")


def _validate_vision_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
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
        DEFINITION.defaults,
        survival_position="after_seed",
        out_dir=Path("runs/stage1"),
        after_physics=(
            _add_environment_args,
            _add_selection_args,
            _add_race_args,
            _add_vision_args,
            _add_curriculum_args,
            add_brain_option_args,
        ),
    )
    args = p.parse_args(argv)
    if args.smoke:
        vars(args).update(DEFINITION.smoke)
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
        EnvironmentMix.from_options(
            args.environment, args.region_side, args.region_biomes, extra_food_density=args.extra_food_density
        )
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
    _validate_race_args(p, args)
    check_brain_options(p, args)
    return args


def _setup(args: RunOptions):
    return foraging_eval.setup(args, compile_catalog())


_OPTIONAL_ROW_FIELDS = (
    ("retina_mean", "ret_mean", ".1f"),
    ("retina_max", "ret_max", ".0f"),
    ("elite_scores_mean", "elite_scores", ".1f"),
    ("elite_age_max", "elite_age", "d"),
    ("alive_champ", "champ", ".4f"),
    ("alive_elites", "el", ".4f"),
    ("alive_children", "ch", ".4f"),
    ("champ_age", "champ_age", "d"),
    ("champ_swapped", "swap", "d"),
    ("race_best_n", "race_n", "d"),
    ("race_best_t", "race_t", "+.2f"),
    ("train_s", "train_s", ".1f"),
    ("train_steps_frac", "train_steps", ".2f"),
    ("eval_alive_frac", "eval_alive_frac", ".4f"),
    ("eval_food_plastic", "eval_plastic", ".3f"),
    ("eval_food_knockout", "eval_knockout", ".3f"),
    ("eval_competitive_rank", "eval_rank", ".3f"),
    ("eval_pop_food_mean", "eval_pop_mean", ".3f"),
    ("holdout_alive_frac", "holdout_alive_frac", ".4f"),
    ("holdout_food_plastic", "holdout_plastic", ".3f"),
    ("holdout_food_knockout", "holdout_knockout", ".3f"),
    ("validation_s", "validation_s", ".1f"),
    ("holdout_s", "holdout_s", ".1f"),
)


def _format_row(row: dict) -> str:
    return (
        f"gen {row['gen']} elapsed={row['elapsed_s']:.1f}s food_mean={row['food_mean']:.3f} "
        f"food_best={row['food_best']:.3f} fitness_mean={row['fitness_mean']:.3f} "
        f"alive_frac={row['alive_frac']:.3f} hidden_mean={row['hidden_mean']:.1f} "
        f"hidden_max={row['hidden_max']:.0f} near_cap={row['hidden_near_cap_frac']:.2f} "
        f"syn_mean={row['synapses_mean']:.1f} syn_max={row['synapses_max']:.0f}"
        + "".join(f" {label}={row[key]:{spec}}" for key, label, spec in _OPTIONAL_ROW_FIELDS if key in row)
    )


STAGE = StageSpec(
    name=DEFINITION.id,
    setup=_setup,
    train_step=_train_step,
    evaluate_best=_evaluate_best,
    evaluate_shared=_evaluate_best,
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
