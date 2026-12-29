"""Share measurement settings between ecosystem gates and catalog sweeps."""

import argparse
import math
from pathlib import Path

import torch

from evolutionary_neural_networks.scenarios.health.verdicts import settling_windows
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device


def add_health_options(parser: argparse.ArgumentParser, output: Path) -> None:
    parser.add_argument("--seeds", type=int, default=8, help="number of seeded worlds (default 8)")
    parser.add_argument(
        "--ticks", type=int, default=2000, help="ticks per world, a multiple of the window (default 2000)"
    )
    parser.add_argument("--window-ticks", type=int, default=100, help="ticks per health window (default 100)")
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], help="grid size X Y Z (default 32 16 32)")
    parser.add_argument("--activity-lo", type=float, default=0.005, help="activity band low edge (default 0.005)")
    parser.add_argument("--activity-hi", type=float, default=0.35, help="activity band high edge (default 0.35)")
    parser.add_argument("--settle-windows", type=int, default=2, help="initial windows skipped for Gate 2 (default 2)")
    parser.add_argument("--out", type=Path, default=output, help="JSON output path")
    parser.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))


def parse_health_options(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds, args.ticks, args.window_ticks, args.grid = 2, 100, 50, [8, 8, 8]
    if getattr(args, "full_adr", False):
        args.seeds, args.ticks, args.grid = 32, 10000, [32, 16, 32]
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.window_ticks < 1 or args.ticks < 1 or args.ticks % args.window_ticks != 0:
        parser.error("--ticks must be a positive multiple of --window-ticks")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("--grid sizes must be even and at least 4")
    if not math.isfinite(args.activity_hi):
        parser.error("--activity-hi must be finite")
    if not 0.0 <= args.activity_lo < args.activity_hi:
        parser.error("--activity-lo must be below --activity-hi and at least 0")
    if args.settle_windows < 0:
        parser.error("--settle-windows must be at least 0")
    return args


def health_config(args: argparse.Namespace) -> dict:
    windows = args.ticks // args.window_ticks
    return {
        "seeds": args.seeds,
        "ticks": args.ticks,
        "window_ticks": args.window_ticks,
        "n_windows": windows,
        "grid": args.grid,
        "activity_lo": args.activity_lo,
        "activity_hi": args.activity_hi,
        "settle_windows": settling_windows(args.settle_windows, windows),
        "smoke": args.smoke,
    }
