"""Run the ADR 0012 Slice 9b building gate (water-retention dam).

The gate checks three things over balanced seeds (four orientations
each). First, `DamBuilder` with placing allowed eats at least 1.5
times the food of the same agent with placing denied (or survives
1.5 times as long). Second, the dam verifies in at least half the
worlds: a brick stands in the breach at the end and water sits on
the garden beds late in the run. Third, persistence pays: a second
life started in the world the builder left behind, with a plain
forager that cannot place, eats more than a forager starting in a
fresh undammed world.

Use `--smoke` for a tiny CPU check (2 seeds, 60 steps, small grid).
Run with `PYTHONPATH=src python experiments/matter_building_gate.py --smoke`.
Prints a table and writes JSON to `experiments/results/matter_building_gate.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder, ReactiveForager
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, reset_bodies, run_steps
from evolutionary_neural_networks.scenarios.building import build_building_cells, make_building_rollout

CATALOG_DIR = (
    pathlib.Path(__file__).resolve().parents[1] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
)
DEFAULT_OUT = pathlib.Path(__file__).resolve().parent / "results" / "matter_building_gate.json"
FULL_GRID = Config(16, 10, 16)
SMOKE_GRID = Config(14, 8, 14)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse gate runner arguments, applying `--smoke` overrides."""
    parser = argparse.ArgumentParser(description="Run the ADR 0012 Slice 9b building gate.")
    parser.add_argument("--seeds", type=int, default=16, help="worlds to run, balanced over 4 sides (default 16)")
    parser.add_argument("--steps", type=int, default=500, help="agent steps per life (default 500)")
    parser.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, 60 steps, 14 by 8 by 14 grid")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="JSON output path")
    parser.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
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
    """Build `seeds` worlds balanced over the four orientations."""
    built = [build_building_cells(grid, chem, seed=s, side=s % 4) for s in range(seeds)]
    cells_list = [cells for cells, _spawn, _meta in built]
    spawns = np.concatenate([spawn for _cells, spawn, _meta in built], axis=0)
    breach = jnp.stack([jnp.asarray(meta["breach_mask"]) for _c, _s, meta in built])
    garden = jnp.stack([jnp.asarray(meta["garden_soil_mask"]) for _c, _s, meta in built])
    return cells_list, spawns, breach, garden


def _init_states(chem, agent, cfg: WorldConfig, cells_list, spawns):
    """Start one fresh world per seed and stack them on a worlds axis."""
    states = [
        init_world(cfg, chem, agent, jax.random.PRNGKey(4000 + s), spawn_pos=spawns[s : s + 1], cells=cells)
        for s, cells in enumerate(cells_list)
    ]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states)


def _genomes(agent, worlds: int):
    """Tile one agent's default params to `(worlds, 1, ...)` genome groups."""
    params = agent.default_params()
    if not params:
        return {}
    return jax.tree.map(lambda x: jnp.broadcast_to(x, (worlds, 1) + x.shape), params)


def _run_rollout(chem, grid: Config, seeds: int, steps: int, allow_place: bool, worlds) -> dict:
    """Run the dam rollout for every seed with placing on or off."""
    cells_list, spawns, breach, garden = worlds
    cfg = _cfg(grid, allow_place)
    agent = DamBuilder()
    states = _init_states(chem, agent, cfg, cells_list, spawns)
    rollout = make_building_rollout(chem, agent, cfg, steps)
    food, alive, placed, dam, retained, verified = rollout(states, _genomes(agent, seeds), breach, garden)
    jax.block_until_ready(verified)
    return {
        "food": float(np.asarray(food, dtype=np.float64).mean()),
        "alive_steps": float(np.asarray(alive, dtype=np.float64).mean()),
        "placed": float(np.asarray(placed, dtype=np.float64).mean()),
        "dam_standing": float(np.asarray(dam, dtype=np.float64).mean()),
        "water_retained": float(np.asarray(retained, dtype=np.float64).mean()),
        "building_verified": float(np.asarray(verified, dtype=np.float64).mean()),
    }


def _food_total(metrics) -> jax.Array:
    """Sum per-step food metrics over steps, keeping the worlds axis."""
    return metrics["food_eaten"].sum(axis=0).mean(axis=1)


def _run_carryover(chem, grid: Config, seeds: int, steps: int, worlds) -> dict:
    """Compare a forager life in the built world against a fresh world."""
    cells_list, spawns, _breach, _garden = worlds
    cfg_place = _cfg(grid, True)
    cfg_life2 = _cfg(grid, False)
    builder = DamBuilder()
    states = _init_states(chem, builder, cfg_place, cells_list, spawns)
    genomes = _genomes(builder, seeds)

    @jax.jit
    def life1(world_states):
        def run(s, g):
            return run_steps(s, g, chem, builder, cfg_place, steps, rate_start_tick=0)

        return jax.vmap(run)(world_states, genomes)

    finals, _hist = life1(states)
    keys = jax.random.split(jax.random.PRNGKey(777), seeds)
    forager = ReactiveForager()
    # reset_bodies converts spawn_pos through numpy, so reset per world on the host.
    reset_states = [
        reset_bodies(
            jax.tree.map(lambda x, s=s: x[s], finals), cfg_life2, chem, forager, keys[s], spawn_pos=spawns[s : s + 1]
        )
        for s in range(seeds)
    ]
    life2_states = jax.tree.map(lambda *xs: jnp.stack(xs), *reset_states)
    fresh_states = _init_states(chem, forager, cfg_life2, cells_list, spawns)
    forager_genomes = _genomes(forager, seeds)

    @jax.jit
    def life2(world_states):
        def run(s, g):
            return run_steps(s, g, chem, forager, cfg_life2, steps, rate_start_tick=0)

        return jax.vmap(run)(world_states, forager_genomes)

    _fin2, metrics2 = life2(life2_states)
    _finf, metrics_fresh = life2(fresh_states)
    life2_food = float(np.asarray(_food_total(metrics2), dtype=np.float64).mean())
    fresh_food = float(np.asarray(_food_total(metrics_fresh), dtype=np.float64).mean())
    return {
        "life2_food": life2_food,
        "fresh_reactive_food": fresh_food,
        "pass": bool(life2_food > fresh_food),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the building gate, print the table, and write the JSON summary."""
    args = parse_args(argv)
    chem = compile_catalog(CATALOG_DIR)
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
    passed = bool(food_pass and verified_pass and carryover["pass"])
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
