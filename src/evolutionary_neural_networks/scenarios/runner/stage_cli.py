"""Build stage command lines and translate validated arguments into run options."""

import argparse
import math
from collections.abc import Mapping
from pathlib import Path

import torch

from evolutionary_neural_networks.brains.io import ARCHITECTURES, matter_brain_config
from evolutionary_neural_networks.scenarios.evolution.population import BRAIN_OPTIONS, stage_start
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_replay, check_replay
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageSpec, run_stage


def parse_device(value: str) -> str:
    """Accept a portable Sim device name without requiring a GPU on the parsing host."""
    try:
        device = torch.device(value)
    except RuntimeError as exc:
        raise argparse.ArgumentTypeError("expected cpu, cuda or cuda:N") from exc
    if value != "cpu" and (device.type != "cuda" or str(device) != value):
        raise argparse.ArgumentTypeError("expected cpu, cuda or cuda:N")
    return value


def run_cli(spec: StageSpec, args: argparse.Namespace, argv: list[str] | None) -> int:
    device = getattr(args, "device", None)
    if device is None or device == str(torch.get_default_device()):
        return _run(spec, args, argv)
    with torch.device(device):
        return _run(spec, args, argv)


def _run(spec: StageSpec, args: argparse.Namespace, argv: list[str] | None) -> int:
    values = {key: value for key, value in vars(args).items() if key not in {"out_dir", "no_write", "device"}}
    if "grid" in values:
        values["grid"] = tuple(values["grid"])
    if values.get("eval_grid") is not None:
        values["eval_grid"] = tuple(values["eval_grid"])
    options = RunOptions(**values)
    saved = options.population
    if saved is not None:
        if saved.config.n_outputs != spec.n_out:
            raise ValueError("Population output count does not match this stage")
        if options.resume_population and saved.state.get("stage") != spec.name:
            raise ValueError("Resume a population in its original stage")
        if options.resume_population and "replay" in saved.state:
            check_replay(saved.state["replay"], capture_replay())
    return run_stage(spec, options, FileResultWriter(_record_brain_options(options, args), spec.name, argv))


def _record_brain_options(options: RunOptions, args: argparse.Namespace) -> argparse.Namespace:
    """Replace each unset brain option with the setting that the run uses, so that its records match the brain."""
    unset = [name for name in (*BRAIN_OPTIONS, "init_conns") if getattr(args, name, False) is None]
    if not unset:
        return args
    _, config = stage_start(options, matter_brain_config())
    return argparse.Namespace(**{**vars(args), **{name: getattr(config, name) for name in unset}})


def add_common_stage_args(
    parser: argparse.ArgumentParser,
    defaults: Mapping,
    *,
    out_dir: Path | None,
    steps_help: str | None = None,
    survival_position: str = "pre_physics",
    smoke_help: str = "tiny CPU check in under 60 seconds",
    before_pop: tuple = (),
    before_eval_seeds: tuple = (),
    after_steps: tuple = (),
    after_physics: tuple = (),
) -> argparse.ArgumentParser:
    """Add the stage scripts' shared flags to `parser` in help order.

    `defaults` are the option defaults of the stage (`scenarios.stages`). They also apply to each flag that a script
    adds without its own default. The `before_*`/`after_*` hooks add a script's own flags (for example `--mode` or
    `--inventory-size`) at the exact position that script has always shown them in `--help`.
    """
    parser.set_defaults(**defaults)
    for add in before_pop:
        add(parser)
    parser.add_argument("--pop", type=int)
    if "agents_per_world" in defaults:
        parser.add_argument("--agents-per-world", type=int)
    parser.add_argument("--elites", type=int)
    parser.add_argument("--mut-std", type=float)
    _add_growth_args(parser)
    parser.add_argument("--seeds", type=int)
    for add in before_eval_seeds:
        add(parser)
    parser.add_argument("--eval-seeds", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--steps", type=int, help=steps_help)
    for add in after_steps:
        add(parser)
    if survival_position == "pre_physics":
        parser.add_argument("--survival-weight", type=float)
    parser.add_argument("--physics-ticks", type=int)
    parser.add_argument("--fluid-flow", action="store_true", help="use the ADR 0020 face solver")
    for add in after_physics:
        add(parser)
    _add_tail_args(parser, survival_position, out_dir, smoke_help)
    return parser


def _growth_patience(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least 1 generation")
    return count


def _layer_window(value: str) -> int:
    length = int(value)
    if length < 2:
        raise argparse.ArgumentTypeError("must be at least 2 generations")
    return length


def _layer_probability(value: str) -> float:
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return probability


def _layer_cost(value: str) -> float:
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return cost


def _add_growth_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("growing brain")
    group.add_argument(
        "--auto-grow",
        action="store_true",
        default=RunOptions.auto_grow,
        help="accepted for compatibility (growth is always enabled)",
    )
    group.add_argument(
        "--growth-patience",
        type=_growth_patience,
        default=RunOptions.growth_patience,
        help="consecutive generations near the hidden neuron limit before widening (default %(default)s)",
    )
    group.add_argument(
        "--layer-window",
        type=_layer_window,
        default=RunOptions.layer_window,
        help="generations per fitness block. Depth trials need four blocks or more (default %(default)s)",
    )
    group.add_argument(
        "--mut-add-layers",
        type=_layer_probability,
        default=RunOptions.mut_add_layers,
        help="chance per eligible child to propose one layer after fitness levels off (default %(default)s)",
    )
    group.add_argument(
        "--mut-del-layers",
        type=_layer_probability,
        default=RunOptions.mut_del_layers,
        help="probability of removing one hidden layer if none was added (default %(default)s)",
    )
    group.add_argument(
        "--layer-cost",
        type=_layer_cost,
        help="training fitness deducted per hidden layer beyond the first (default depends on the stage)",
    )


def _add_tail_args(parser, survival_position, out_dir, smoke_help):
    parser.add_argument("--grid", nargs=3, type=int, metavar=("X", "Y", "Z"))
    parser.add_argument("--gens", type=int)
    parser.add_argument("--seed", type=int)
    if survival_position == "after_seed":
        parser.add_argument("--survival-weight", type=float)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--init-genome", type=Path, default=None)
    start.add_argument("--init-population", type=Path, help="start generation zero from all saved genomes")
    start.add_argument("--resume-population", type=Path, help="continue a population up to --gens total generations")
    parser.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        help="brain of a new population (default: as in the starting file, else growing)",
    )
    parser.add_argument(
        "--device",
        type=parse_device,
        default=str(torch.get_default_device()),
        help="run the brain and Sim on cpu, cuda or cuda:N (default: current PyTorch device)",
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
        help="learn differently from far sight, near sight, the front cell, the body, and neurons "
        "(default: as in the starting file, else off)",
    )
    parser.add_argument(
        "--camera",
        action=argparse.BooleanOptionalAction,
        help="append 96 forward RGB-D features to the input projection (default: saved setting or on)",
    )
    parser.add_argument(
        "--camera-grid",
        action=argparse.BooleanOptionalAction,
        help="include 256 spatial inputs from the forward camera (default: saved setting or on with camera)",
    )
    parser.add_argument(
        "--td-value",
        action=argparse.BooleanOptionalAction,
        help="learn a local value prediction and use its error, including action costs, for plasticity",
    )
    parser.add_argument(
        "--plastic-layers",
        action=argparse.BooleanOptionalAction,
        help="learn camera filters, projection and hidden matrices from local perturbations during a life",
    )
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--hidden-layers",
        "--residual-layers",
        dest="residual_layers",
        metavar="N",
        type=int,
        help="start with N hidden matrices after the input projection (default: saved depth or 1). "
        "Use 0 to keep only the projection before the plastic readout.",
    )
    layout.add_argument(
        "--direct-readout",
        action="store_true",
        help="start a new growing brain without a projection or hidden layers",
    )
    parser.add_argument(
        "--mutation-effect",
        type=float,
        default=0.0,
        help="shrink mutation noise until the action logits move by at most this root mean square (0 disables)",
    )


def check_brain_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stop with a usage error when the mutation effect limit or the layer count is out of range."""
    if args.td_value and args.architecture not in (None, "growing"):
        parser.error("--td-value requires --architecture growing")
    projected = not args.direct_readout and args.architecture in (None, "growing")
    if args.plastic_layers and not projected:
        parser.error("--plastic-layers requires a growing brain with an input projection")
    if args.camera and not projected:
        parser.error("--camera requires a growing brain with an input projection")
    if args.camera_grid and (args.camera is False or not projected):
        parser.error("--camera-grid requires a projected growing brain with a camera")
    if args.residual_layers is not None and args.residual_layers < 0:
        parser.error("--hidden-layers must be 0 or more")
    if (args.residual_layers or args.direct_readout) and args.architecture not in (None, "growing"):
        parser.error("hidden layers and direct readout require --architecture growing")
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
