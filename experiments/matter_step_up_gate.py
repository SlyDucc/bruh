"""Run the Stage 4 step-up gate-first check (brief 199, mail 201).

Before any step-up evolution, the scripted `StepBuilder` must beat
its own no-place ablation by at least 2x food and verify building
on held-out rotated seeds, and must beat the Stage 3 best genome
and the limited-vision Stage 1 best genome zero-shot under the
current senses. The bar applies at ledge height 2; height 3 is
reported only. Exits 1 when the bar fails so no evolution starts.

Run with `PYTHONPATH=src python experiments/matter_step_up_gate.py`.
Prints a table and writes JSON to `experiments/results/matter_step_up_gate.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import RandomAgent, StepBuilder
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.tasks.step_up import build_step_up_cells, make_step_up_rollout, step_up_chem

ROOT = pathlib.Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
DEFAULT_OUT = ROOT / "experiments" / "results" / "matter_step_up_gate.json"
SEED_BASE = 40_000
FLAG_NAMES = ("placed_in_apron", "step_standing", "reached_ledge", "building_verified")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse gate runner arguments, applying `--smoke` overrides."""
    parser = argparse.ArgumentParser(description="Run the Stage 4 step-up gate-first check.")
    parser.add_argument("--seeds", type=int, default=8, help="held-out worlds per height (default 8)")
    parser.add_argument("--steps", type=int, default=300, help="agent steps per episode (default 300)")
    parser.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, 60 steps, 12 by 10 by 12 grid")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="JSON output path")
    parser.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds = min(args.seeds, 2)
        args.steps = min(args.steps, 60)
        args.out = args.out.with_name(args.out.stem + "_smoke" + args.out.suffix)
    if args.seeds < 1 or args.steps < 1:
        parser.error("seeds and steps must be positive")
    return args


def _cfg(grid: Config, allow_place: bool) -> WorldConfig:
    """Return the gate world config: solo agent, four inventory slots."""
    body = BodyConfig(inventory_size=4, allow_place=allow_place)
    return WorldConfig(grid=grid, body=body, max_agents=1, physics_ticks=4)


def _worlds(chem, grid: Config, ledge_height: int, seeds: int):
    """Build held-out worlds balanced over the four orientations."""
    built = [
        build_step_up_cells(grid, chem, seed=SEED_BASE + s, side=s % 4, ledge_height=ledge_height) for s in range(seeds)
    ]
    cells_list = [cells for cells, _spawn, _meta in built]
    spawns = np.concatenate([spawn for _cells, spawn, _meta in built], axis=0)
    aprons = jnp.stack([jnp.asarray(meta["apron_mask"]) for _c, _s, meta in built])
    plateaus = jnp.stack([jnp.asarray(meta["plateau_mask"]) for _c, _s, meta in built])
    return cells_list, spawns, aprons, plateaus, int(built[0][2]["top_y"])


def _states(chem, agent, cfg: WorldConfig, cells_list, spawns):
    """Start one fresh world per seed and stack them on a worlds axis."""
    states = [
        init_world(cfg, chem, agent, jax.random.PRNGKey(4000 + s), spawn_pos=spawns[s : s + 1], cells=cells)
        for s, cells in enumerate(cells_list)
    ]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states)


def _scripted_genomes(agent, worlds: int):
    """Tile one scripted agent's default params to `(worlds, 1, ...)`."""
    params = batched_params(agent.default_params(), 1)
    if not params:
        return {}
    return jax.tree.map(lambda x: jnp.broadcast_to(x, (worlds,) + x.shape), params)


def _evolved(path: pathlib.Path, worlds: int):
    """Load one evolved genome as a tiled brain and `(worlds, 1, ...)` genomes."""
    genome, loaded_cfg, _meta = load_genome(path)
    brain = GrowingBrain({**matter_brain_config(), **(loaded_cfg or {})})
    tiled = tile_genome(genome, worlds)
    genomes = jax.tree.map(lambda x: x.reshape((worlds, 1) + x.shape[1:]), tiled)
    return brain, genomes


def _run(
    chem_build, chem_roll, grid: Config, ledge_height: int, seeds: int, steps: int, agent, genomes, allow_place: bool
) -> dict:
    """Run the step-up rollout for every seed with placing on or off."""
    cells_list, spawns, aprons, plateaus, top_y = _worlds(chem_build, grid, ledge_height, seeds)
    cfg = _cfg(grid, allow_place)
    states = _states(chem_build, agent, cfg, cells_list, spawns)
    rollout = make_step_up_rollout(chem_roll, agent, cfg, steps, top_y)
    food, alive, placed, standing, reached, verified = rollout(states, genomes, aprons, plateaus)
    jax.block_until_ready(verified)
    result = {
        "food": float(np.asarray(food, dtype=np.float64).mean()),
        "alive_steps": float(np.asarray(alive, dtype=np.float64).mean()),
    }
    for name, flags in zip(FLAG_NAMES, (placed, standing, reached, verified), strict=True):
        result[name] = float(np.asarray(flags, dtype=np.float64).mean())
    return result


def main(argv: list[str] | None = None) -> int:
    """Run every gate agent at both heights, print the table, and write JSON."""
    args = parse_args(argv)
    chem = compile_catalog(CATALOG_DIR)
    chem_roll = step_up_chem(chem)
    grid = Config(12, 10, 12) if args.smoke else Config(14, 10, 14)
    stage3_path = ROOT / "experiments" / "results" / "stage3-run1" / "best_genome.npz"
    stage1lv_path = ROOT / "experiments" / "results" / "stage1-limited-vision" / "best_genome.npz"
    started = time.perf_counter()
    summary: dict = {"mode": "smoke" if args.smoke else "full", "seeds": args.seeds, "steps": args.steps}
    summary["stage3_genome_loaded"] = stage3_path.is_file()
    summary["stage1_limited_vision_loaded"] = stage1lv_path.is_file()
    for height in (2, 3):
        builder = StepBuilder()
        agents = [
            ("step_builder", builder, _scripted_genomes(builder, args.seeds), True),
            ("step_builder_no_place", builder, _scripted_genomes(builder, args.seeds), False),
        ]
        if stage3_path.is_file():
            brain3, genomes3 = _evolved(stage3_path, args.seeds)
            agents.append(("stage3_best", brain3, genomes3, True))
        if stage1lv_path.is_file():
            brain1, genomes1 = _evolved(stage1lv_path, args.seeds)
            agents.append(("stage1_limited_vision", brain1, genomes1, True))
        random_agent = RandomAgent()
        agents.append(("random", random_agent, _scripted_genomes(random_agent, args.seeds), True))
        rows = {}
        for name, agent, genomes, allow_place in agents:
            rows[name] = _run(chem, chem_roll, grid, height, args.seeds, args.steps, agent, genomes, allow_place)
            row = rows[name]
            print(
                f"h={height} {name}: food={row['food']:.1f} alive={row['alive_steps']:.0f} "
                f"placed={row['placed_in_apron']:.2f} standing={row['step_standing']:.2f} "
                f"reached={row['reached_ledge']:.2f} verified={row['building_verified']:.2f}",
                flush=True,
            )
        summary[f"h{height}"] = rows
    h2 = summary["h2"]
    sb = h2["step_builder"]
    bar = {
        "food_at_least_2x_no_place": bool(sb["food"] >= 2.0 * h2["step_builder_no_place"]["food"] and sb["food"] > 0),
        "beats_stage3": bool("stage3_best" in h2 and sb["food"] > h2["stage3_best"]["food"]),
        "beats_stage1_limited_vision": bool(
            "stage1_limited_vision" not in h2 or sb["food"] > h2["stage1_limited_vision"]["food"]
        ),
        "verified_at_least_0.70": bool(sb["building_verified"] >= 0.70),
        "no_place_verified_zero": bool(h2["step_builder_no_place"]["building_verified"] == 0.0),
    }
    passed = bool(all(bar.values()))
    summary["bar_h2"] = bar
    summary["pass"] = passed
    summary["elapsed_s"] = round(time.perf_counter() - started, 1)
    print(f"Gate bar (h=2): {bar} -> {'PASS' if passed else 'FAIL'} in {summary['elapsed_s']:.1f}s")
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
