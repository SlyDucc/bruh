"""Run ADR 0012 Gates 1 to 4 on a seeded environment without agents.

Gate 1 checks move conservation. Gate 2 checks windowed activity.
Gate 3 checks edible recovery after deletion. Gate 4 checks the
water, fire, and plant cycles. All four run in batches over seeds. The script prints a summary
table and writes strict JSON. It does not modify the catalog.
It exits with 1 when a gate fails.

Gate 2 pass rule: after the settle windows, the median activity is
inside the activity band, is positive, and at least half of the
remaining windows are inside the band. Gate 3 pass rule: the mean
recovery ratio is at least 0.5 and every seed deletes to zero
edible cells. Gate 4 pass rule: each cycle completes on at least
half of the seeds.

Use `--smoke` for a tiny CPU check (2 seeds, 100 ticks, a 50 tick
window, and an 8 by 8 by 8 grid, the smallest ecosystem grid). Use `--full-adr` for 32 seeds,
10000 ticks, and the default grid.
Run `.venv/bin/python experiments/gates/ecosystem_gates.py --smoke`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.environments import (
    DEFAULT_ENVIRONMENT,
    ENVIRONMENTS,
    build_environment_cells,
)
from evolutionary_neural_networks.scenarios.health import (
    check_move_conservation,
    cycles_complete,
    measure_health,
    measure_recovery,
)
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks
from evolutionary_neural_networks.tensors import as_numpy, tree_stack

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "matter_gates.json"
CYCLE_EVENT_FIELDS = (
    "evap",
    "condense",
    "ignitions",
    "burnouts",
    "post_fire_growth",
    "sprouts",
    "seed_emits",
    "maturations",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse gate runner arguments, applying `--full-adr` and `--smoke` overrides."""
    parser = argparse.ArgumentParser(description="Run ADR 0012 Gates 1-4 on a seeded environment without agents.")
    parser.add_argument("--environment", choices=sorted(ENVIRONMENTS), default=DEFAULT_ENVIRONMENT)
    parser.add_argument(
        "--physics-ticks",
        type=int,
        default=4,
        help="select the pass rates for this many ticks per agent step (default 4). --ticks sets the total duration",
    )
    parser.add_argument("--seeds", type=int, default=8, help="number of seeded worlds (default 8)")
    parser.add_argument(
        "--ticks", type=int, default=2000, help="ticks per world, a multiple of the window (default 2000)"
    )
    parser.add_argument("--window-ticks", type=int, default=100, help="ticks per health window (default 100)")
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32], help="grid size X Y Z (default 32 16 32)")
    parser.add_argument("--fluid-flow", action="store_true", help="use the ADR 0020 face solver")
    parser.add_argument("--full-adr", action="store_true", help="override to 32 seeds, 10000 ticks, 32 16 32 grid")
    parser.add_argument("--activity-lo", type=float, default=0.005, help="activity band low edge (default 0.005)")
    parser.add_argument("--activity-hi", type=float, default=0.35, help="activity band high edge (default 0.35)")
    parser.add_argument("--settle-windows", type=int, default=2, help="initial windows skipped for Gate 2 (default 2)")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="JSON output path")
    parser.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
    parser.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, 100 ticks, window 50, grid 8 8 8")
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds, args.ticks, args.window_ticks, args.grid = 2, 100, 50, [8, 8, 8]
    if args.full_adr:
        args.seeds, args.ticks, args.grid = 32, 10000, [32, 16, 32]
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if not 1 <= args.physics_ticks < 2**31:
        parser.error("--physics-ticks must be a positive signed 32-bit integer")
    if args.window_ticks < 1 or args.ticks < 1 or args.ticks % args.window_ticks != 0:
        parser.error("--ticks must be a positive multiple of --window-ticks")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("--grid sizes must be even and at least 4")
    if not 0.0 <= args.activity_lo < args.activity_hi:
        parser.error("--activity-lo must be below --activity-hi and at least 0")
    if args.settle_windows < 0:
        parser.error("--settle-windows must be at least 0")
    return args


def _stack_cells(grid: Config, chem, seeds: int, environment: str):
    cells = [build_environment_cells(environment, grid, chem, seed) for seed in range(seeds)]
    return tree_stack(cells)


def _floats(values) -> list[float]:
    return [float(v) for v in as_numpy(values).reshape(-1)]


def _run_gate1(stacked, chem, keys, gate1_ticks):
    """Run Gate 1 conservation over all seeds and return (conserved, elapsed seconds)."""
    t0 = time.perf_counter()
    conserved, _, _ = check_move_conservation(stacked, chem, keys, gate1_ticks)
    return as_numpy(conserved), time.perf_counter() - t0


def _run_health_recovery(stacked, chem, keys, n_windows, window_ticks, rates):
    """Time the two measurements separately, including the wait for device work."""
    t0 = time.perf_counter()
    report = measure_health(stacked, chem, keys, n_windows, window_ticks, rates=rates)
    if keys.is_cuda:
        torch.cuda.synchronize(keys.device)
    timings = {"gate2_gate4_s": time.perf_counter() - t0}
    t0 = time.perf_counter()
    rec = measure_recovery(stacked, chem, keys, n_windows, window_ticks, rates=rates)
    if keys.is_cuda:
        torch.cuda.synchronize(keys.device)
    timings["gate3_s"] = time.perf_counter() - t0
    return report, rec, timings


def _gate1_block(conserved, seeds: int, gate1_ticks: int) -> dict:
    """Build the Gate 1 conservation result block."""
    return {
        "pass": bool(as_numpy(conserved).all()),
        "conserved_seeds": int(as_numpy(conserved).sum()),
        "seeds": int(seeds),
        "ticks": int(gate1_ticks),
    }


def _gate2_block(report, args: argparse.Namespace, n_windows: int):
    """Build the Gate 2 activity result block and return it with the settle count."""
    activity = as_numpy(report.activity_per_window, dtype=np.float64)
    settle = min(args.settle_windows, max(0, n_windows - 1)) if n_windows > 1 else 0
    post = activity[:, settle:] if settle else activity
    median_activity = float(np.median(post)) if post.size else 0.0
    in_band = (post >= args.activity_lo) & (post <= args.activity_hi)
    in_band_fraction = float(in_band.mean()) if post.size else 0.0
    gate2_pass = bool(
        median_activity > 0.0 and args.activity_lo <= median_activity <= args.activity_hi and in_band_fraction >= 0.5
    )
    block = {
        "pass": gate2_pass,
        "median": median_activity,
        "min": float(post.min()) if post.size else 0.0,
        "max": float(post.max()) if post.size else 0.0,
        "in_band_fraction": in_band_fraction,
        "per_seed_median": [float(np.median(row)) for row in post],
        "per_seed_min": [float(v) for v in post.min(axis=1)] if post.size else [],
        "per_seed_max": [float(v) for v in post.max(axis=1)] if post.size else [],
        "rule": "median in band and positive, and at least half of post-settle windows in band",
    }
    return block, settle


def _gate3_block(rec) -> dict:
    ratios = _floats(rec.recovery_ratio)
    mean_ratio = float(np.mean(ratios)) if ratios else 0.0
    after_delete = [int(v) for v in as_numpy(rec.edible_after_delete).reshape(-1)]
    return {
        "pass": bool(mean_ratio >= 0.5 and all(v == 0 for v in after_delete)),
        "mean_recovery_ratio": mean_ratio,
        "fraction_seeds_ratio_ge_0_5": float(np.mean([r >= 0.5 for r in ratios])) if ratios else 0.0,
        "per_seed_ratio": ratios,
        "edible_start": [int(v) for v in as_numpy(rec.edible_start).reshape(-1)],
        "edible_after_delete": after_delete,
        "edible_final": [int(v) for v in as_numpy(rec.edible_final).reshape(-1)],
    }


def _gate4_block(report) -> dict:
    complete = cycles_complete(report.cycles)
    cycle_results = {}
    gate4_pass = True
    for name in ("water", "fire", "plant"):
        done = [bool(v) for v in as_numpy(complete[name]).reshape(-1)]
        count = int(sum(done))
        passed_cycle = bool(done) and count * 2 >= len(done)
        gate4_pass = gate4_pass and passed_cycle
        cycle_results[name] = {
            "complete": count,
            "seeds": len(done),
            "fraction": count / len(done) if done else 0.0,
            "pass": passed_cycle,
        }
    event_totals = {name: int(as_numpy(getattr(report.cycles, name)).sum()) for name in CYCLE_EVENT_FIELDS}
    return {"pass": bool(gate4_pass), "cycles": cycle_results, "event_totals": event_totals}


def _config_block(args: argparse.Namespace, n_windows: int, gate1_ticks: int, settle: int) -> dict:
    return {
        "environment": args.environment,
        "physics_ticks": args.physics_ticks,
        "seeds": int(args.seeds),
        "ticks": int(args.ticks),
        "window_ticks": int(args.window_ticks),
        "n_windows": int(n_windows),
        "grid": [int(v) for v in args.grid],
        "activity_lo": float(args.activity_lo),
        "activity_hi": float(args.activity_hi),
        "settle_windows": int(settle),
        "gate1_ticks": int(gate1_ticks),
        "smoke": bool(args.smoke),
        "full_adr": bool(args.full_adr),
        "fluid_flow": args.fluid_flow,
    }


def _evolution_block(report, chem, window_ticks: int) -> dict:
    """Keep the unperturbed trajectory separate from the edible deletion check."""
    counts = as_numpy(report.material_history)
    return {
        "ticks": [i * window_ticks for i in range(counts.shape[-2])],
        "materials": {name: counts[..., i].tolist() for i, name in enumerate(chem.names)},
    }


def run_gates(args: argparse.Namespace) -> dict:
    """Run Gates 1 to 4 and return the strict-JSON result dictionary."""
    chem = compile_catalog()
    grid = Config(*args.grid)
    n_windows = args.ticks // args.window_ticks
    gate1_ticks = min(200, args.ticks)
    started = time.perf_counter()
    stacked = _stack_cells(grid, chem, args.seeds, args.environment)
    if args.fluid_flow:
        stacked = enable_flow(stacked, chem)
    keys = rng.split(rng.key(0), args.seeds)
    conserved, gate1_s = _run_gate1(stacked, chem, keys, gate1_ticks)
    rates = pass_rates_for_ticks(args.physics_ticks)
    report, rec, timings = _run_health_recovery(stacked, chem, keys, n_windows, args.window_ticks, rates)
    timings = {"gate1_s": gate1_s, **timings, "total_s": time.perf_counter() - started}
    gate2, settle = _gate2_block(report, args, n_windows)
    gates = {
        "gate1_conservation": _gate1_block(conserved, args.seeds, gate1_ticks),
        "gate2_activity": gate2,
        "gate3_recovery": _gate3_block(rec),
        "gate4_cycles": _gate4_block(report),
    }
    return {
        "config": _config_block(args, n_windows, gate1_ticks, settle),
        "timings_s": {k: float(v) for k, v in timings.items()},
        "gates": gates,
        "evolution": _evolution_block(report, chem, args.window_ticks),
        "all_pass": bool(all(g["pass"] for g in gates.values())),
    }


def _print_table(result: dict) -> None:
    cfg, gates, timings = result["config"], result["gates"], result["timings_s"]
    grid_text = "x".join(map(str, cfg["grid"]))
    print(f"matter gates: {cfg['environment']}, pass rates for {cfg['physics_ticks']} physics ticks per step")
    print(f"{cfg['seeds']} seeds x {cfg['ticks']} ticks, grid {grid_text}, window {cfg['window_ticks']}")
    print(
        f"timings_s gate1={timings['gate1_s']:.2f} gate2+4={timings['gate2_gate4_s']:.2f} "
        f"gate3={timings['gate3_s']:.2f} total={timings['total_s']:.2f}"
    )
    g1 = gates["gate1_conservation"]
    print(
        f"Gate 1 conservation  {'PASS' if g1['pass'] else 'FAIL'}  "
        f"{g1['conserved_seeds']}/{g1['seeds']} seeds conserved over {g1['ticks']} ticks"
    )
    g2 = gates["gate2_activity"]
    print(
        f"Gate 2 activity      {'PASS' if g2['pass'] else 'FAIL'}  median={g2['median']:.4f} "
        f"min={g2['min']:.4f} max={g2['max']:.4f} in_band={g2['in_band_fraction']:.2f} "
        f"band=[{cfg['activity_lo']}, {cfg['activity_hi']}]"
    )
    g3 = gates["gate3_recovery"]
    print(
        f"Gate 3 recovery      {'PASS' if g3['pass'] else 'FAIL'}  "
        f"mean_ratio={g3['mean_recovery_ratio']:.3f} "
        f"seeds>=0.5={g3['fraction_seeds_ratio_ge_0_5']:.2f} after_delete={g3['edible_after_delete']}"
    )
    g4 = gates["gate4_cycles"]
    cyc = " ".join(
        f"{name}={g4['cycles'][name]['complete']}/{g4['cycles'][name]['seeds']}" for name in ("water", "fire", "plant")
    )
    print(f"Gate 4 cycles        {'PASS' if g4['pass'] else 'FAIL'}  {cyc}")
    ev = g4["event_totals"]
    print("Gate 4 events " + " ".join(f"{k}={ev[k]}" for k in CYCLE_EVENT_FIELDS))
    print(f"ALL {'PASS' if result['all_pass'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    """Run the gates, print the table, and write JSON unless `--no-write`."""
    args = parse_args(argv)
    with torch.device(args.device):
        result = run_gates(args)
    _print_table(result)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"wrote {args.out}")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
