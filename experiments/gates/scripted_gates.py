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
experiments/gates/scripted_gates.py --smoke`. The script prints a
gate table and writes strict JSON to
`experiments/results/matter_scripted_gates.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.matter.agents.senses import sense_all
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
from evolutionary_neural_networks.matter.scripted.scoring import _liquid_mask, _place_scores
from evolutionary_neural_networks.matter.scripted.steering import _aim_choice
from evolutionary_neural_networks.matter.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import (
    batched_params,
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

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "matter_scripted_gates.json"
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
    parser.add_argument(
        "--trace-failing",
        type=int,
        default=0,
        help="trace the first N failing A2 seeds (one water-missing, one placed-missing) and exit",
    )
    parser.add_argument("--fluid-flow", action="store_true", help="use the ADR 0020 face solver")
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


def make_chain_trace_fn(agent, cfg, chem, n_steps: int, meta: dict):
    """Jitted ChainAgent rollout recording per-step phase, action, and terrace counts."""
    genomes = batched_params(agent.default_params(), int(cfg.max_agents))
    berm = jnp.asarray(meta["berm"], jnp.int32)
    x0, x1, z0, z1, y = (int(v) for v in meta["terrace"])
    clay_id = material_id(chem, "clay")
    water_id = material_id(chem, "water")
    seed_id = material_id(chem, "seed")
    plant_id = material_id(chem, "plant")

    def scan_body(state, offset):
        next_state, _metrics = step_world(state, genomes, chem, agent, cfg)
        spatial, scalar, aim = sense_all(state.cells, state.bodies, chem, cfg.body)
        obs = BrainObs(
            spatial=spatial,
            scalar=scalar,
            aim_features=aim,
            reward_delta=state.last_reward_delta,
            born=jnp.zeros_like(state.last_reward_delta, dtype=jnp.bool_),
        )
        recorded, _carry = jax.vmap(agent.apply)(genomes, state.brain_carry, obs)
        near_cells = obs.spatial[0, :27]
        mat = next_state.cells.material
        region = mat[x0:x1, y, z0:z1]
        carry = state.brain_carry
        hist = {
            "pos": next_state.bodies.pos[0],
            "facing": next_state.bodies.facing[0],
            "phase": carry["phase"][0],
            "timer": carry["timer"][0],
            "dug": carry["dug"][0] if "dug" in carry else jnp.zeros((), jnp.bool_),
            "inv_has": next_state.bodies.inv_has[0, 0],
            "liquid_near": jnp.any(_liquid_mask(near_cells)),
            "place_hit": _aim_choice(_place_scores(near_cells), 0.5)[0],
            "choice": jnp.argmax(recorded.logits[0, 7:13]),
            "pitch": recorded.logits[0, 4],
            "yaw": recorded.logits[0, 5],
            "berm_changed": jnp.any(mat[berm[:, 0], berm[:, 1], berm[:, 2]] != clay_id),
            "water_cnt": (region == water_id).sum(),
            "seed_cnt": (region == seed_id).sum(),
            "plant_cnt": (region == plant_id).sum(),
        }
        return next_state, hist

    def run(state):
        _final, hist = jax.lax.scan(scan_body, state, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)
        return hist

    return jax.jit(run)


def find_failing_seeds(chem, cfg, grid, seeds: int, steps: int) -> list[tuple[int, dict, object, object, dict]]:
    """Return one water-missing and one placed-missing failing seed, when present."""
    agent = ChainAgent()
    classify = make_trace_fn(agent, cfg, chem, steps, record=True)
    found: dict[str, tuple] = {}
    for seed in range(seeds):
        cells, spawn, meta = build_depth_task(grid, chem, seed)
        state = init_state(cells, spawn, chem, agent, cfg, jax.random.PRNGKey(2000 + seed))
        hist, _final = classify(state)
        parts = chain_parts(hist, np.asarray(cells.material), meta, chem)
        if not parts["water_in_terrace"]:
            found.setdefault("water_missing", (seed, parts, cells, spawn, meta))
        elif not parts["seed_placed"]:
            found.setdefault("placed_missing", (seed, parts, cells, spawn, meta))
        if len(found) == 2:
            break
    return [found[key] for key in ("water_missing", "placed_missing") if key in found]


def print_chain_trace(hist: dict, seed: int, parts: dict) -> None:
    """Print transition steps plus every 15th step for one traced seed."""
    print(f"A2 trace seed {seed}: parts={parts}")
    a = {name: np.asarray(value) for name, value in hist.items()}
    cols = ("phase", "dug", "inv_has", "berm_changed")
    prev = None
    for step in range(len(a["phase"])):
        state_now = tuple(int(a[c][step]) for c in cols)
        water_pos = bool(a["water_cnt"][step] > 0)
        transition = prev is not None and (state_now != prev or water_pos != bool(a["water_cnt"][step - 1] > 0))
        if transition or step % 15 == 0:
            pos = a["pos"][step]
            print(
                f"{step} | ({pos[0]},{pos[1]},{pos[2]}) | {int(a['facing'][step])} | "
                f"phase={int(a['phase'][step])} timer={int(a['timer'][step])} dug={int(a['dug'][step])} "
                f"inv={int(a['inv_has'][step])} liq={int(a['liquid_near'][step])} place={int(a['place_hit'][step])} "
                f"choice={int(a['choice'][step])} aim=({float(a['pitch'][step]):.2f},{float(a['yaw'][step]):.2f}) "
                f"water={int(a['water_cnt'][step])} seed={int(a['seed_cnt'][step])} plant={int(a['plant_cnt'][step])}"
            )
        prev = state_now


def run_trace_failing(chem, args, grid) -> int:
    """Classify A2 seeds, then print compact traces for the first failing ones."""
    steps = min(300, args.steps_depth)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=4, fluid_flow=args.fluid_flow)
    picked = find_failing_seeds(chem, cfg, grid, args.seeds, steps)[: args.trace_failing]
    if not picked:
        print("A2 trace: no failing seeds found")
        return 0
    agent = ChainAgent()
    trace_fns = {}
    for seed, parts, cells, spawn, meta in picked:
        key = (meta["terrace"], tuple(meta["berm"][0]))
        if key not in trace_fns:
            trace_fns[key] = make_chain_trace_fn(agent, cfg, chem, steps, meta)
        state = init_state(cells, spawn, chem, agent, cfg, jax.random.PRNGKey(2000 + seed))
        hist = trace_fns[key](state)
        jax.block_until_ready(hist["phase"])
        print_chain_trace(hist, seed, parts)
    return 0


def run_gate_a1(chem, lives: int, steps: int, fluid_flow=False) -> dict:
    """Trigger one-step interactions with the random agent over seeded lives."""
    agent = RandomAgent()
    cfg = WorldConfig(grid=REACH_GRID, max_agents=1, physics_ticks=4, fluid_flow=fluid_flow)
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


def run_depth(chem, seeds: int, steps: int, grid: Config, fluid_flow=False) -> dict:
    """Run the depth task for the chain, baselines, and random control."""
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=4, fluid_flow=fluid_flow)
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


def run_adaptation(chem, seeds: int, steps: int, shift: int, grid: Config, fluid_flow=False) -> dict:
    """Compare adaptive and fixed foragers after the chemistry flip."""
    chem1, chem2 = phase_chems(chem)
    cfg = WorldConfig(grid=grid, max_agents=1, physics_ticks=4, fluid_flow=fluid_flow)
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


def _print_gates(args, gate_a1, gate_depth, gate_c, passed, elapsed) -> None:
    """Print the Slice 8 gate table for one completed run."""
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


def _summary(args, gate_a1, gate_depth, gate_c, passed, elapsed) -> dict:
    """Build the strict-JSON summary dictionary for one completed run."""
    return {
        "fluid_flow": args.fluid_flow,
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


def main(argv: list[str] | None = None) -> int:
    """Run all Slice 8 gates, print the table, and write the JSON summary."""
    args = parse_args(argv)
    chem = compile_catalog()
    depth_grid = Config(12, 8, 12) if args.smoke else Config(16, 12, 16)
    adapt_grid = Config(12, 8, 12) if args.smoke else Config(16, 10, 16)
    if args.trace_failing > 0:
        return run_trace_failing(chem, args, depth_grid)
    started = time.perf_counter()
    gate_a1 = run_gate_a1(chem, args.lives_a1, args.steps_a1, args.fluid_flow)
    gate_depth = run_depth(chem, args.seeds, args.steps_depth, depth_grid, args.fluid_flow)
    gate_c = run_adaptation(chem, args.seeds, args.steps_adapt, args.shift, adapt_grid, args.fluid_flow)
    elapsed = time.perf_counter() - started
    passed = bool(gate_a1["pass"] and gate_depth["gate_a2_pass"] and gate_depth["gate_b_pass"] and gate_c["pass"])
    _print_gates(args, gate_a1, gate_depth, gate_c, passed, elapsed)
    summary = _summary(args, gate_a1, gate_depth, gate_c, passed, elapsed)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
