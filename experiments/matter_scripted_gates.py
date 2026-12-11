"""Run the ADR 0012 Slice 8 scripted-agent gates (Reachable, Depth, Adaptation).

Gate A1 needs the random agent to trigger at least 80 percent of
seven one-step interactions across seeded sandbox lives. Gate A2
needs the irrigation chain to complete under the chain agent and
almost never under the random agent, on the depth task truncated
to 300 steps. Gate B needs the chain agent to eat at least 1.5
times the food of either baseline on the depth task. Gate C needs
the adaptive forager to eat at least 1.5 times the fixed forager
after the mid-life chemistry flip.

Use `--smoke` for a tiny CPU check. Run with the package on
`PYTHONPATH`, for example `PYTHONPATH=src python
experiments/matter_scripted_gates.py --smoke`. The script prints a
gate table and writes strict JSON to
`experiments/results/matter_scripted_gates.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import jax
import numpy as np

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import (
    AdaptiveForager,
    ChainAgent,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    WaitNearWater,
)
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.scripted_tasks import (
    build_adaptation_task,
    build_depth_task,
    build_reachable_task,
    chain_parts,
    init_state,
    interaction_detectors,
    make_trace_fn,
    mean_food,
    phase_chems,
    post_shift_food,
)

CATALOG_DIR = (
    pathlib.Path(__file__).resolve().parents[1] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
)
DEFAULT_OUT = pathlib.Path(__file__).resolve().parent / "results" / "matter_scripted_gates.json"
REACH_GRID = Config(12, 10, 12)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse gate runner arguments, applying `--smoke` overrides."""
    parser = argparse.ArgumentParser(description="Run ADR 0012 Slice 8 scripted gates.")
    parser.add_argument("--seeds", type=int, default=16, help="seeds per depth/adaptation gate (default 16)")
    parser.add_argument("--lives-a1", type=int, default=32, help="random lives for Gate A1 (default 32)")
    parser.add_argument("--steps-a1", type=int, default=200, help="steps per A1 life (default 200)")
    parser.add_argument("--steps-depth", type=int, default=400, help="steps per depth life (default 400)")
    parser.add_argument("--steps-adapt", type=int, default=300, help="steps per adaptation life (default 300)")
    parser.add_argument("--shift", type=int, default=150, help="adaptation flip step (default 150)")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT, help="JSON output path")
    parser.add_argument("--no-write", action="store_true", help="print the table but do not write JSON")
    parser.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, short rollouts, small grids")
    args = parser.parse_args(argv)
    if args.smoke:
        args.seeds, args.lives_a1 = 2, 4
        args.steps_a1, args.steps_depth, args.steps_adapt, args.shift = 40, 60, 60, 30
    if args.seeds < 1 or args.lives_a1 < 1 or min(args.steps_a1, args.steps_depth, args.steps_adapt) < 1:
        parser.error("seeds, lives, and steps must be positive")
    if not 0 < args.shift < args.steps_adapt:
        parser.error("shift must lie inside the adaptation rollout")
    return args


def _rows(hist: dict, limit: int) -> dict:
    """Return the trace history truncated to the first `limit` steps."""
    return {name: value[:limit] for name, value in hist.items()}


def _verdict(passed: bool) -> str:
    """Return the short pass or fail word for one gate."""
    return "PASS" if passed else "FAIL"


def run_gate_a1(chem, lives: int, steps: int) -> dict:
    """Trigger one-step interactions with the random agent over seeded lives."""
    agent = RandomAgent()
    cfg = WorldConfig(grid=REACH_GRID, max_agents=1, physics_ticks=4)
    trace = make_trace_fn(agent, cfg, chem, steps, record=True)
    hits: set[str] = set()
    for seed in range(lives):
        cells, spawn = build_reachable_task(REACH_GRID, chem, seed)
        state = init_state(cells, spawn, chem, agent, cfg, jax.random.PRNGKey(1000 + seed))
        hist, _final = trace(state)
        found = interaction_detectors(hist, np.asarray(cells.material), np.asarray(cells.sound), chem)
        hits.update(name for name, seen in found.items() if seen)
    return {
        "detectors_hit": len(hits),
        "detectors": sorted(hits),
        "fraction": len(hits) / 7.0,
        "pass": len(hits) / 7.0 >= 0.8,
    }


def run_depth(chem, seeds: int, steps: int, grid: Config) -> dict:
    """Run the depth task for the chain, baselines, and random control."""
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=4)
    agents = {"chain": ChainAgent(), "reactive": ReactiveForager(), "wait": WaitNearWater(), "random": RandomAgent()}
    traces = {
        name: make_trace_fn(agent, cfg, chem, steps, record=name in ("chain", "random"))
        for name, agent in agents.items()
    }
    foods: dict[str, list[np.ndarray]] = {name: [] for name in agents}
    chain_done = random_done = 0
    link_counts: dict[str, int] = {}
    for seed in range(seeds):
        cells, spawn, meta = build_depth_task(grid, chem, seed)
        initial = np.asarray(cells.material)
        for name, agent in agents.items():
            state = init_state(cells, spawn, chem, agent, cfg, jax.random.PRNGKey(2000 + seed))
            hist, _final = traces[name](state)
            jax.block_until_ready(hist["food"])
            foods[name].append(np.asarray(hist["food"], dtype=np.float64)[:, 0])
            if name in ("chain", "random"):
                parts = chain_parts(_rows(hist, min(300, steps)), initial, meta, chem)
                if name == "chain":
                    chain_done += int(all(parts.values()))
                    for link, seen in parts.items():
                        link_counts[link] = link_counts.get(link, 0) + int(seen)
                else:
                    random_done += int(all(parts.values()))
    means = {name: mean_food(np.stack(rows)) for name, rows in foods.items()}
    result = {
        "chain_food": means["chain"],
        "reactive_food": means["reactive"],
        "wait_food": means["wait"],
        "chain_completion": chain_done / seeds,
        "random_completion": random_done / seeds,
        "links": link_counts,
    }
    result["gate_b_pass"] = bool(
        means["chain"] > 0 and means["chain"] >= 1.5 * means["reactive"] and means["chain"] >= 1.5 * means["wait"]
    )
    result["gate_a2_pass"] = bool(random_done / seeds < 0.10 and chain_done / seeds >= 0.70)
    return result


def run_adaptation(chem, seeds: int, steps: int, shift: int, grid: Config) -> dict:
    """Compare adaptive and fixed foragers after the chemistry flip."""
    chem1, chem2 = phase_chems(chem)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=4)
    result = {}
    for name, agent in (("adaptive", AdaptiveForager()), ("fixed", FixedForager())):
        trace = make_trace_fn(agent, cfg, chem1, steps, chem2=chem2, shift_step=shift)
        rows = []
        for seed in range(seeds):
            cells, spawn = build_adaptation_task(grid, chem, seed)
            state = init_state(cells, spawn, chem1, agent, cfg, jax.random.PRNGKey(3000 + seed))
            hist, _final = trace(state)
            jax.block_until_ready(hist["food"])
            rows.append(np.asarray(hist["food"], dtype=np.float64)[:, 0])
        result[f"{name}_post_shift_food"] = post_shift_food(np.stack(rows), shift)
        result[f"{name}_total_food"] = mean_food(np.stack(rows))
    result["pass"] = bool(
        result["adaptive_post_shift_food"] > 0
        and result["adaptive_post_shift_food"] >= 1.5 * result["fixed_post_shift_food"]
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """Run all Slice 8 gates, print the table, and write the JSON summary."""
    args = parse_args(argv)
    chem = compile_catalog(CATALOG_DIR)
    depth_grid = Config(12, 8, 12) if args.smoke else Config(16, 12, 16)
    adapt_grid = Config(12, 8, 12) if args.smoke else Config(16, 10, 16)
    started = time.perf_counter()
    gate_a1 = run_gate_a1(chem, args.lives_a1, args.steps_a1)
    gate_depth = run_depth(chem, args.seeds, args.steps_depth, depth_grid)
    gate_c = run_adaptation(chem, args.seeds, args.steps_adapt, args.shift, adapt_grid)
    elapsed = time.perf_counter() - started
    passed = bool(gate_a1["pass"] and gate_depth["gate_a2_pass"] and gate_depth["gate_b_pass"] and gate_c["pass"])
    print(f"Slice 8 scripted gates ({'smoke' if args.smoke else 'full'}), {elapsed:.1f}s")
    a1_line = f"Gate A1 reachable interactions: {gate_a1['detectors_hit']}/7 ({gate_a1['fraction']:.1%})"
    print(f"{a1_line} {_verdict(gate_a1['pass'])}")
    print(f"  detectors: {', '.join(gate_a1['detectors']) or 'none'}")
    a2_line = (
        f"Gate A2 chain completion: chain {gate_depth['chain_completion']:.1%}, "
        f"random {gate_depth['random_completion']:.1%}"
    )
    print(f"{a2_line} {_verdict(gate_depth['gate_a2_pass'])}")
    links = gate_depth.get("links", {})
    if links:
        link_line = ", ".join(f"{name} {count}/{args.seeds}" for name, count in links.items())
        print(f"  A2 links (chain): {link_line}")
    b_line = (
        f"Gate B depth food: chain {gate_depth['chain_food']:.1f}, reactive {gate_depth['reactive_food']:.1f}, "
        f"wait {gate_depth['wait_food']:.1f}"
    )
    print(f"{b_line} {_verdict(gate_depth['gate_b_pass'])}")
    c_line = (
        f"Gate C post-shift food: adaptive {gate_c['adaptive_post_shift_food']:.1f}, "
        f"fixed {gate_c['fixed_post_shift_food']:.1f}"
    )
    print(f"{c_line} {_verdict(gate_c['pass'])}")
    print(f"Overall: {_verdict(passed)}")
    summary = {
        "mode": "smoke" if args.smoke else "full",
        "seeds": args.seeds,
        "lives_a1": args.lives_a1,
        "steps": {"a1": args.steps_a1, "depth": args.steps_depth, "adapt": args.steps_adapt, "shift": args.shift},
        "elapsed_s": elapsed,
        "gate_a1": gate_a1,
        "gate_a2": {
            "pass": gate_depth["gate_a2_pass"],
            "chain_completion": gate_depth["chain_completion"],
            "random_completion": gate_depth["random_completion"],
            "links": gate_depth.get("links", {}),
        },
        "gate_b": {
            "pass": gate_depth["gate_b_pass"],
            "chain_food": gate_depth["chain_food"],
            "reactive_food": gate_depth["reactive_food"],
            "wait_food": gate_depth["wait_food"],
        },
        "gate_c": gate_c,
        "pass": passed,
    }
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
