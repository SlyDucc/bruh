"""Run the ADR 0012 Slice 9b building gate (water-retention dam).

The gate checks four things over balanced seeds (four orientations
each). First, `DamBuilder` with placing allowed eats at least 1.5
times the food of the same agent with placing denied (or survives
1.5 times as long). Second, the dam verifies in at least half the
worlds: solids fill the whole breach late in the run and water is
left behind it at the end. Third, most worlds lose their water
without a dam, because water that stays anyway proves nothing.
Fourth, persistence pays: a second life started in the world the
builder left behind, with a plain forager that cannot place, eats
more than a forager starting in a fresh undammed world.

Use `--smoke` for a tiny CPU check (2 seeds, 60 steps, small grid).
Run `.venv/bin/python experiments/gates/building_gate.py --smoke`.
Prints a table and writes JSON to `experiments/results/matter_building_gate.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.scripted import DamBuilder, ReactiveForager
from evolutionary_neural_networks.scenarios.tasks.building import build_building_cells, make_building_rollout
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, reset_bodies, run_steps
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_map, tree_stack

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "matter_building_gate.json"
FULL_GRID = Config(16, 10, 16)
SMOKE_GRID = Config(14, 8, 14)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse gate runner arguments, applying `--smoke` overrides."""
    parser = argparse.ArgumentParser(description="Run the ADR 0012 Slice 9b building gate.")
    parser.add_argument("--seeds", type=int, default=32, help="worlds to run, balanced over 4 sides (default 32)")
    parser.add_argument("--steps", type=int, default=500, help="agent steps per life (default 500)")
    parser.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, 60 steps, 14 by 8 by 14 grid")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="JSON output path")
    parser.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds = min(args.seeds, 2)
        args.steps = min(args.steps, 60)
    if args.seeds < 1 or args.steps < 1:
        parser.error("seeds and steps must be positive")
    return args


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _cfg(grid: Config, allow_place: bool) -> WorldConfig:
    """Return the gate world config: solo agent, four inventory slots."""
    body = BodyConfig(inventory_size=4, allow_place=allow_place)
    return WorldConfig(grid=grid, body=body, max_agents=1, physics_ticks=4)


def _build_worlds(chem, grid: Config, seeds: int):
    built = [build_building_cells(grid, chem, seed=s, side=s % 4) for s in range(seeds)]
    cells = tree_stack([cells for cells, _spawn, _meta in built])
    spawns = torch.as_tensor(np.stack([spawn for _cells, spawn, _meta in built]), dtype=torch.int32)
    breach = torch.as_tensor(np.stack([meta["breach_mask"] for _c, _s, meta in built]))
    pit = torch.as_tensor(np.stack([meta["pit_mask"] for _c, _s, meta in built]))
    return cells, spawns, breach, pit


def _init_states(chem, agent, cfg: WorldConfig, cells, spawns):
    keys = torch.stack([rng.key(4000 + i, device="cpu") for i in range(len(spawns))]).to(cells.material.device)
    return init_world(cfg, chem, agent, keys, spawn_pos=spawns, cells=cells)


def _genomes(agent, worlds: int):
    """Tile one agent's default params to `(worlds, 1, ...)` genome groups."""
    params = agent.default_params()
    return tree_map(lambda x: torch.broadcast_to(x, (worlds, 1) + x.shape), params)


def _run_rollout(chem, grid: Config, seeds: int, steps: int, allow_place: bool, worlds) -> dict:
    cells, spawns, breach, pit = worlds
    cfg = _cfg(grid, allow_place)
    agent = DamBuilder()
    states = _init_states(chem, agent, cfg, cells, spawns)
    rollout = make_building_rollout(chem, agent, cfg, steps)
    food, alive, placed, dam, retained, verified = rollout(states, _genomes(agent, seeds), breach, pit)
    return {
        "food": float(as_numpy(food, dtype=np.float64).mean()),
        "alive_steps": float(as_numpy(alive, dtype=np.float64).mean()),
        "placed": float(as_numpy(placed, dtype=np.float64).mean()),
        "dam_standing": float(as_numpy(dam, dtype=np.float64).mean()),
        "water_retained": float(as_numpy(retained, dtype=np.float64).mean()),
        "building_verified": float(as_numpy(verified, dtype=np.float64).mean()),
    }


def _food_total(metrics) -> torch.Tensor:
    """Sum food over steps and average it over agents: `(worlds, steps, agents)` to `(worlds,)`."""
    return metrics["food_eaten"].sum(dim=1).mean(dim=1)


def _run_carryover(chem, grid: Config, seeds: int, steps: int, worlds) -> dict:
    cells, spawns, _breach, _pit = worlds
    cfg_place = _cfg(grid, True)
    cfg_life2 = _cfg(grid, False)
    builder = DamBuilder()
    states = _init_states(chem, builder, cfg_place, cells, spawns)
    genomes = _genomes(builder, seeds)

    finals, _ = run_steps(states, genomes, chem, builder, cfg_place, steps, rate_start_tick=0)
    keys = rng.split(rng.key(777), seeds)
    forager = ReactiveForager(skip_bricks=True)
    life2_states = reset_bodies(finals, cfg_life2, chem, forager, keys, spawn_pos=spawns)
    fresh_states = _init_states(chem, forager, cfg_life2, cells, spawns)
    forager_genomes = _genomes(forager, seeds)

    def life2(world_states):
        return run_steps(world_states, forager_genomes, chem, forager, cfg_life2, steps, rate_start_tick=0)

    _fin2, metrics2 = life2(life2_states)
    _finf, metrics_fresh = life2(fresh_states)
    life2_food = float(as_numpy(_food_total(metrics2), dtype=np.float64).mean())
    fresh_food = float(as_numpy(_food_total(metrics_fresh), dtype=np.float64).mean())
    return {
        "life2_food": life2_food,
        "fresh_reactive_food": fresh_food,
        "pass": bool(life2_food > fresh_food),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the building gate, print the table, and write the JSON summary."""
    args = parse_args(argv)
    with torch.device(args.device):
        return _execute(args)


def _execute(args: argparse.Namespace) -> int:
    chem = compile_catalog()
    grid = SMOKE_GRID if args.smoke else FULL_GRID
    worlds = _build_worlds(chem, grid, args.seeds)
    started = time.perf_counter()
    placed_on = _run_rollout(chem, grid, args.seeds, args.steps, True, worlds)
    placed_off = _run_rollout(chem, grid, args.seeds, args.steps, False, worlds)
    carryover = _run_carryover(chem, grid, args.seeds, args.steps, worlds)
    elapsed = time.perf_counter() - started
    food_pass = bool(
        placed_on["food"] >= 1.5 * placed_off["food"] or placed_on["alive_steps"] >= 1.5 * placed_off["alive_steps"]
    )
    verified_pass = bool(placed_on["building_verified"] >= 0.5)
    drain_pass = bool(placed_off["water_retained"] < 0.5)
    passed = bool(food_pass and verified_pass and drain_pass and carryover["pass"])
    print(f"Slice 9b building gate ({'smoke' if args.smoke else 'full'}), {elapsed:.1f}s")
    food_line = (
        f"Food: place {placed_on['food']:.1f} vs no-place {placed_off['food']:.1f}; "
        f"alive {placed_on['alive_steps']:.0f} vs {placed_off['alive_steps']:.0f}"
    )
    print(f"{food_line} {_verdict(food_pass)}")
    dam_line = (
        f"Dam verified: {placed_on['building_verified']:.1%} (standing {placed_on['dam_standing']:.1%}, "
        f"retained {placed_on['water_retained']:.1%}, placed {placed_on['placed']:.1%})"
    )
    print(f"{dam_line} {_verdict(verified_pass)}")
    print(f"Water kept without a dam: {placed_off['water_retained']:.1%} {_verdict(drain_pass)}")
    carry_line = f"Carryover life 2 food: {carryover['life2_food']:.1f} vs fresh {carryover['fresh_reactive_food']:.1f}"
    print(f"{carry_line} {_verdict(carryover['pass'])}")
    print(f"Overall: {_verdict(passed)}")
    summary = {
        "mode": "smoke" if args.smoke else "full",
        "seeds": args.seeds,
        "steps": args.steps,
        "grid": [grid.size_x, grid.size_y, grid.size_z],
        "elapsed_s": elapsed,
        "place_true": placed_on,
        "place_false": placed_off,
        "carryover": carryover,
        "pass": passed,
    }
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
