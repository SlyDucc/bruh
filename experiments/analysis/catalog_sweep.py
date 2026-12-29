"""Sweep catalog parameters for ADR 0012 Gates 2 to 4 over the same seeded worlds.

Each candidate supplies its own chemistry to Sim. The script ranks candidates by gates passed,
clipped recovery, cycle completion, and activity inside the band. It prints the top five and
writes strict JSON.

`--max-seconds` is a wall-clock budget checked between runs, so a
run in progress finishes and the script still prints and saves.
Use `--smoke` for a tiny CPU check (3 runs, 2 seeds, 100 ticks, a
50 tick window, and an 8 by 8 by 8 grid, the smallest ecosystem grid).
Run `.venv/bin/python experiments/analysis/catalog_sweep.py --smoke`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from dataclasses import asdict

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.environments.sweep_params import SweepParams, apply_sweep_params
from evolutionary_neural_networks.scenarios.health import cycles_complete, measure_health, measure_recovery, verdicts
from evolutionary_neural_networks.scenarios.runner import health_cli
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_stack

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "matter_sweep.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse sweep arguments, applying the `--smoke` override."""
    parser = argparse.ArgumentParser(description="Sweep catalog parameters for Gates 2-4.")
    parser.add_argument("--runs", type=int, default=24, help="candidate parameter sets (default 24)")
    health_cli.add_health_options(parser, DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0, help="sweep RNG seed (default 0)")
    parser.add_argument(
        "--max-seconds", type=float, default=300.0, help="wall-clock budget checked between runs (default 300)"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="tiny run: 3 runs, 2 seeds, 100 ticks, window 50, grid 8 8 8"
    )
    args = health_cli.parse_health_options(parser, argv)
    if args.smoke:
        args.runs = 3
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    return args


def sample_params(rng: np.random.Generator) -> SweepParams:
    """Draw one candidate from the sweep ranges."""

    def log_uniform(lo: float, hi: float) -> float:
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    return SweepParams(
        heat_speedup=log_uniform(1e5, 1e6),
        evap_rate=log_uniform(0.01, 0.2),
        plant_emit_rate=log_uniform(0.2, 2.5),
        plant_max_age=int(rng.integers(40, 161)),
        flammability_scale=log_uniform(0.5, 3.0),
        burn_heat_scale=log_uniform(0.5, 2.5),
    )


def _score(activity, ratios, after_delete, complete, args: argparse.Namespace) -> dict:
    gate2 = verdicts.activity_verdict(activity, args.activity_lo, args.activity_hi, args.settle_windows)
    gate3 = verdicts.recovery_verdict(ratios, after_delete)
    gate4 = verdicts.cycle_verdict(complete)
    gates_passed = sum(gate["pass"] for gate in (gate2, gate3, gate4))
    in_band_fraction = gate2["in_band_fraction"]
    mean_ratio = gate3["mean_recovery_ratio"]
    cycle_rates = {name: cycle["fraction"] for name, cycle in gate4["cycles"].items()}
    clipped_recovery = float(np.clip(mean_ratio, 0.5, 2.0))
    return {
        "gates_passed": gates_passed,
        "gate2_activity": gate2["pass"],
        "gate3_recovery": gate3["pass"],
        "gate4_cycles": gate4["pass"],
        "median_activity": gate2["median"],
        "activity_in_band_fraction": in_band_fraction,
        "mean_recovery_ratio": mean_ratio,
        "clipped_recovery_ratio": clipped_recovery,
        "per_seed_ratio": gate3["per_seed_ratio"],
        "cycle_rates": cycle_rates,
        "rank_key": [gates_passed, clipped_recovery, float(sum(cycle_rates.values())), round(in_band_fraction, 6)],
    }


def _run_candidate(index, params, base_chem, stacked, keys, args) -> dict:
    chem = apply_sweep_params(base_chem, params)
    run_started = time.perf_counter()
    n_windows = args.ticks // args.window_ticks
    report = measure_health(stacked, chem, keys, n_windows, args.window_ticks)
    rec = measure_recovery(stacked, chem, keys, n_windows, args.window_ticks)
    scored = _score(
        report.activity_per_window,
        rec.recovery_ratio,
        rec.edible_after_delete,
        cycles_complete(report.cycles),
        args,
    )
    entry = {
        "run": index,
        "params": asdict(params),
        "seconds": float(time.perf_counter() - run_started),
        "edible_start": [int(v) for v in as_numpy(rec.edible_start).reshape(-1)],
        **scored,
    }
    print(
        f"run {index}: gates2-4={scored['gates_passed']}/3 recovery={scored['mean_recovery_ratio']:.3f} "
        f"activity={scored['median_activity']:.4f} cycles={scored['cycle_rates']}",
        flush=True,
    )
    return entry


def _sweep_config(args: argparse.Namespace, runs_completed: int, started: float) -> dict:
    return {
        "runs_requested": int(args.runs),
        "runs_completed": runs_completed,
        **health_cli.health_config(args),
        "seed": int(args.seed),
        "max_seconds": float(args.max_seconds),
        "elapsed_s": float(time.perf_counter() - started),
    }


def run_sweep(args: argparse.Namespace) -> dict:
    """Run the sweep and return the strict-JSON result."""
    base_chem = compile_catalog()
    grid = Config(*args.grid)
    generator = np.random.default_rng(int(args.seed))
    candidates = [sample_params(generator) for _ in range(args.runs)]
    cells = [build_ecosystem_cells(grid, base_chem, seed) for seed in range(args.seeds)]
    stacked = tree_stack(cells)
    keys = rng.split(rng.key(0), args.seeds)
    started = time.perf_counter()
    results = []
    for index, params in enumerate(candidates):
        if index > 0 and time.perf_counter() - started >= args.max_seconds:
            break
        results.append(_run_candidate(index, params, base_chem, stacked, keys, args))
    ranked = sorted(results, key=lambda e: tuple(e["rank_key"]), reverse=True)
    for rank, entry in enumerate(ranked):
        entry["rank"] = rank
    return {
        "config": _sweep_config(args, len(results), started),
        "results_ranked": ranked,
        "note": "All candidates use the same starting cells and keys.",
    }


def _print_top5(result: dict) -> None:
    cfg = result["config"]
    print(f"matter sweep: {cfg['runs_completed']}/{cfg['runs_requested']} runs in {cfg['elapsed_s']:.2f}s")
    for entry in result["results_ranked"][:5]:
        p = entry["params"]
        g2 = "P" if entry["gate2_activity"] else "F"
        g3 = "P" if entry["gate3_recovery"] else "F"
        g4 = "P" if entry["gate4_cycles"] else "F"
        print(
            f"rank {entry['rank']} run {entry['run']}: gates2-4={entry['gates_passed']}/3 G2={g2} G3={g3} G4={g4} "
            f"recovery={entry['mean_recovery_ratio']:.3f} activity={entry['median_activity']:.4f}"
        )
        print(
            f"  heat={p['heat_speedup']:.3g} evap={p['evap_rate']:.3g} "
            f"plant_emit={p['plant_emit_rate']:.3g} max_age={p['plant_max_age']} "
            f"flamm={p['flammability_scale']:.2f} burnheat={p['burn_heat_scale']:.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the sweep, print the top five, and write JSON unless `--no-write`."""
    args = parse_args(argv)
    with torch.device(args.device):
        result = run_sweep(args)
    _print_top5(result)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
