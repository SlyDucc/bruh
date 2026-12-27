"""Run the communication Gate-First check.

The scripted scout/listener pair must beat its muted and deaf
ablations, and a peeker that ignores the signal and looks into both
doorways, on held-out rotated seeds (50000..50007) before any
evolution starts. Prints the gate bar and writes JSON to
`experiments/results/matter_comm_gate.json`. This script only
reports PASS or FAIL.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.scripted import RandomAgent
from evolutionary_neural_networks.scenarios.tasks.comm import (
    EVAL_SEED_BASE,
    build_comm_cells,
    comm_chem,
    make_comm_rollout,
    signal_mutual_info_bits,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_stack

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "experiments" / "results" / "matter_comm_gate.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse gate runner arguments, applying `--smoke` overrides."""
    p = argparse.ArgumentParser(description="Run the communication Gate-First check.")
    p.add_argument("--seeds", type=int, default=8, help="held-out seeds (default 8)")
    p.add_argument("--steps", type=int, default=100, help="steps in the single trial (default 100)")
    p.add_argument("--grid", nargs=3, type=int, default=[16, 10, 16], metavar=("X", "Y", "Z"))
    p.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, 20 steps, 14 by 10 by 14 grid")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSON output path")
    p.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
    p.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    args = p.parse_args(argv)
    if args.smoke:
        args.seeds, args.steps, args.grid = min(args.seeds, 2), min(args.steps, 20), [14, 10, 14]
        args.out = args.out.with_name(args.out.stem + "_smoke" + args.out.suffix)
    if args.seeds < 1 or args.steps < 1:
        p.error("seeds and steps must be positive")
    return args


def _run_arm(
    chem_c, grid: Config, seeds: int, steps: int, scout, listener, allow_signal: bool, allow_hear: bool
) -> dict:
    """Run one gate arm over the held-out seeds and return per-seed rows plus means."""
    body = BodyConfig(signal_channels=2, allow_signal=allow_signal, allow_hear=allow_hear)
    cfg = WorldConfig(grid=grid, body=body, max_agents=2, physics_ticks=1)
    worlds, spawns, facings, west, east, foods = [], [], [], [], [], []
    for i in range(seeds):
        seed, side, food_side = EVAL_SEED_BASE + i, (i // 2) % 4, i % 2
        cells, spawn, meta = build_comm_cells(grid, chem_c, seed=seed, side=side, food_side=food_side)
        worlds.append(cells)
        spawns.append(spawn)
        facings.append(meta["init_facing"])
        west.append(meta["west_mask"])
        east.append(meta["east_mask"])
        foods.append(food_side)
    cells = tree_stack(worlds)
    keys = torch.stack([rng.key(4000 + i, device="cpu") for i in range(seeds)]).to(cells.material.device)
    positions = torch.as_tensor(np.stack(spawns), dtype=torch.int32)
    states = init_world(cfg, chem_c, listener, keys, spawn_pos=positions, cells=cells)
    facing = torch.as_tensor(np.stack(facings), dtype=torch.int32)
    states = states.replace(bodies=states.bodies.replace(facing=facing))
    rng_keys = rng.split(rng.key(777), seeds)
    rollout = make_comm_rollout(chem_c, scout, listener, cfg, steps_per_trial=steps, trials=1)
    out = rollout(
        states,
        tile_genome(scout.default_params(), seeds),
        tile_genome(listener.default_params(), seeds),
        torch.as_tensor(np.stack(west)),
        torch.as_tensor(np.stack(east)),
        torch.as_tensor(foods, dtype=torch.int32),
        rng_keys,
    )
    food = as_numpy(out[0])
    signals, correct, any_choice = map(as_numpy, out[2:5])
    rows = [
        {
            "seed": EVAL_SEED_BASE + i,
            "side": (i // 2) % 4,
            "food_side": foods[i],
            "food": float(food[i]),
            "chose_correct": bool(correct[i]),
            "chose_any": bool(any_choice[i]),
            "scout_sig_mean": signals[i, 0].tolist(),
        }
        for i in range(seeds)
    ]
    return {
        "food": float(np.mean([r["food"] for r in rows])),
        "choice_accuracy": float(np.mean([r["chose_correct"] for r in rows])),
        "signal_mi_bits": signal_mutual_info_bits(signals, np.asarray(foods)),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    """Run every gate arm, print the bar, and write JSON."""
    args = parse_args(argv)
    with torch.device(args.device):
        return _execute(args)


def _execute(args: argparse.Namespace) -> int:
    from evolutionary_neural_networks.scenarios.scripted.comm import (  # noqa: PLC0415
        ScriptedListener,
        ScriptedPeeker,
        ScriptedScout,
    )

    started = time.perf_counter()
    chem_c = comm_chem(compile_catalog())
    grid = Config(args.grid[0], args.grid[1], args.grid[2])
    scout, listener = ScriptedScout(), ScriptedListener()
    arms = {
        "active": _run_arm(chem_c, grid, args.seeds, args.steps, scout, listener, True, True),
        "muted": _run_arm(chem_c, grid, args.seeds, args.steps, scout, listener, False, True),
        "deaf": _run_arm(chem_c, grid, args.seeds, args.steps, scout, listener, True, False),
        "peeker": _run_arm(chem_c, grid, args.seeds, args.steps, scout, ScriptedPeeker(), True, True),
        "random": _run_arm(chem_c, grid, args.seeds, args.steps, scout, RandomAgent(), True, True),
    }
    for name, arm in arms.items():
        print(
            f"{name}: food={arm['food']:.1f} choice_accuracy={arm['choice_accuracy']:.3f} "
            f"signal_mi_bits={arm['signal_mi_bits']:.3f}",
            flush=True,
        )
    active = arms["active"]
    bar = {
        "active_food_at_least_1.5x_muted": bool(active["food"] >= 1.5 * arms["muted"]["food"] and active["food"] > 0),
        "active_food_at_least_1.5x_deaf": bool(active["food"] >= 1.5 * arms["deaf"]["food"] and active["food"] > 0),
        "active_food_at_least_1.5x_peeker": bool(active["food"] >= 1.5 * arms["peeker"]["food"] and active["food"] > 0),
        "choice_accuracy_at_least_0.85": bool(active["choice_accuracy"] >= 0.85),
        "signal_mi_bits_at_least_0.70": bool(active["signal_mi_bits"] >= 0.70),
    }
    passed = bool(all(bar.values()))
    summary = {
        "mode": "smoke" if args.smoke else "full",
        "seeds": args.seeds,
        "steps": args.steps,
        "grid": args.grid,
        "scripted_active_food": active["food"],
        "scripted_muted_food": arms["muted"]["food"],
        "scripted_deaf_food": arms["deaf"]["food"],
        "scripted_peeker_food": arms["peeker"]["food"],
        "random_food": arms["random"]["food"],
        "choice_accuracy_active": active["choice_accuracy"],
        "signal_mi_bits": active["signal_mi_bits"],
        "arms": {
            name: {"food": a["food"], "choice_accuracy": a["choice_accuracy"], "signal_mi_bits": a["signal_mi_bits"]}
            for name, a in arms.items()
        },
        "per_seed": {name: a["rows"] for name, a in arms.items()},
        "bar": bar,
        "pass": passed,
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    print(f"Gate bar: {bar} -> {'PASS' if passed else 'FAIL'} in {summary['elapsed_s']:.1f}s")
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
