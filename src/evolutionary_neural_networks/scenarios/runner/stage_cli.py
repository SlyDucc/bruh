"""Build stage command lines and translate validated arguments into run options."""

import argparse
import math
import sys
from pathlib import Path

from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.scenarios.evolution.population import BRAIN_OPTIONS, stage_start
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageSpec, run_stage


def run_cli(spec: StageSpec, args: argparse.Namespace, argv: list[str] | None) -> int:
    values = {key: value for key, value in vars(args).items() if key not in {"out_dir", "no_write"}}
    if "grid" in values:
        values["grid"] = tuple(values["grid"])
    if values.get("eval_grid") is not None:
        values["eval_grid"] = tuple(values["eval_grid"])
    options = RunOptions(**values)
    saved = options.population
    if saved is not None:
        if saved.config.n_outputs != spec.n_out:
            raise ValueError("Population output count does not match this stage")
        if options.resume_population and saved.state.get("stage") != Path(sys.argv[0]).stem:
            raise ValueError("Resume a population in its original stage")
    return run_stage(spec, options, FileResultWriter(_record_brain_options(options, args), argv))


def _record_brain_options(options: RunOptions, args: argparse.Namespace) -> argparse.Namespace:
    """Replace each unset brain option with the setting that the run uses, so that its records match the brain."""
    unset = [name for name in BRAIN_OPTIONS if getattr(args, name, False) is None]
    if not unset:
        return args
    _, config = stage_start(options, matter_brain_config())
    return argparse.Namespace(**{**vars(args), **{name: getattr(config, name) for name in unset}})


def add_common_stage_args(
    parser: argparse.ArgumentParser,
    *,
    pop: int = 64,
    agents_per_world: int | None = 1,
    elites: int = 8,
    mut_std: float = 0.05,
    seeds: int = 4,
    eval_seeds: int = 8,
    eval_every: int = 10,
    steps: int | None = 400,
    steps_help: str | None = None,
    physics_ticks: int = 4,
    survival_weight: float | None = 0.005,
    survival_position: str = "pre_physics",
    grid: list[int] | None = None,
    gens: int = 200,
    seed: int = 0,
    init_genome: bool = True,
    out_dir: Path | None = Path("runs/stage"),
    smoke_help: str = "tiny CPU check in under 60 seconds",
    before_pop: tuple = (),
    before_eval_seeds: tuple = (),
    after_steps: tuple = (),
    after_physics: tuple = (),
) -> argparse.ArgumentParser:
    """Add the stage scripts' shared flags to `parser` in help order.

    Each script passes its differing defaults explicitly and shares the
    rest, so every CLI default stays byte-identical. The `before_*`/`after_*` hooks add a script's
    own flags (for example `--mode` or `--inventory-size`) at the exact
    position that script has always shown them in `--help`.
    """
    grid_default = [16, 10, 16] if grid is None else grid
    for add in before_pop:
        add(parser)
    parser.add_argument("--pop", type=int, default=pop)
    if agents_per_world is not None:
        parser.add_argument("--agents-per-world", type=int, default=agents_per_world)
    parser.add_argument("--elites", type=int, default=elites)
    parser.add_argument("--mut-std", type=float, default=mut_std)
    parser.add_argument("--seeds", type=int, default=seeds)
    for add in before_eval_seeds:
        add(parser)
    parser.add_argument("--eval-seeds", type=int, default=eval_seeds)
    parser.add_argument("--eval-every", type=int, default=eval_every)
    parser.add_argument("--steps", type=int, default=steps, help=steps_help)
    for add in after_steps:
        add(parser)
    if survival_weight is not None and survival_position == "pre_physics":
        parser.add_argument("--survival-weight", type=float, default=survival_weight)
    parser.add_argument("--physics-ticks", type=int, default=physics_ticks)
    parser.add_argument("--fluid-flow", action="store_true", help="use the ADR 0020 face solver")
    for add in after_physics:
        add(parser)
    _add_tail_args(
        parser, grid_default, gens, seed, survival_weight, survival_position, init_genome, out_dir, smoke_help
    )
    return parser


def _add_tail_args(
    parser, grid_default, gens, seed, survival_weight, survival_position, init_genome, out_dir, smoke_help
):
    parser.add_argument("--grid", nargs=3, type=int, default=grid_default, metavar=("X", "Y", "Z"))
    parser.add_argument("--gens", type=int, default=gens)
    parser.add_argument("--seed", type=int, default=seed)
    if survival_weight is not None and survival_position == "after_seed":
        parser.add_argument("--survival-weight", type=float, default=survival_weight)
    if init_genome:
        start = parser.add_mutually_exclusive_group()
        start.add_argument("--init-genome", type=Path, default=None)
        start.add_argument("--init-population", type=Path, help="start generation zero from all saved genomes")
        start.add_argument(
            "--resume-population", type=Path, help="continue a population up to --gens total generations"
        )
        parser.add_argument(
            "--architecture",
            choices=ARCHITECTURES,
            help="brain of a new population (default: as in the starting file, else growing)",
        )
    parser.add_argument("--out-dir", type=Path, default=out_dir)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--smoke", action="store_true", help=smoke_help)


def add_brain_option_args(parser: argparse.ArgumentParser) -> None:
    """Add the opt-in learning and mutation options of the brain."""
    parser.add_argument(
        "--inherit-decay",
        action=argparse.BooleanOptionalAction,
        help="decay weights toward their inherited values instead of zero (default: as in the starting file, else off)",
    )
    parser.add_argument(
        "--input-rules",
        action=argparse.BooleanOptionalAction,
        help="learn differently from far sight, near sight, the aimed cell, the body, and neurons "
        "(default: as in the starting file, else off)",
    )
    parser.add_argument(
        "--mutation-effect",
        type=float,
        default=0.0,
        help="shrink mutation noise until the action logits move by at most this root mean square (0 disables)",
    )


def check_brain_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stop with a usage error when the mutation effect limit is not a finite number of 0 or more."""
    if not math.isfinite(args.mutation_effect) or args.mutation_effect < 0.0:
        parser.error("--mutation-effect must be finite and 0 or more")


def check_stage_args(parser: argparse.ArgumentParser, args: argparse.Namespace, *, solo_stage: str = "") -> None:
    """Stop with a usage error when the shared counts are out of range. `solo_stage` names a one-agent stage."""
    if args.pop < 1 or args.agents_per_world < 1 or args.pop % args.agents_per_world:
        parser.error("--pop must be a positive multiple of --agents-per-world")
    if solo_stage and args.agents_per_world != 1:
        parser.error(f"{solo_stage} is solo-only: --agents-per-world must be 1")
    if not 1 <= args.elites <= args.pop:
        parser.error("--elites must be from 1 to --pop")
    if min(args.seeds, args.eval_seeds, args.eval_every, args.gens, args.steps) < 1:
        parser.error("--seeds, --eval-seeds, --eval-every, --gens, and --steps must be 1 or more")
