"""Run the food-v1 benchmark.

    python -m evolutionary_neural_networks.bench --snapshot runs/viewer-.../snapshots/X.pkl
    python -m evolutionary_neural_networks.bench            # fresh (unevolved) genomes of each type
    python -m evolutionary_neural_networks.bench --snapshot X.pkl --agents-per-type 64 --save-genomes 8

Scores agents from a saved population (or fresh random genomes) and the reference brains (random, still,
greedy) on the same seeds, and writes results.json. The main score is food eaten in the arena; "skill" is
that score placed between random (0) and greedy (1). With --save-genomes N, also writes the genomes of the N
scored agents with the most food (of all types) to genomes.npz next to results.json; read it with
snapshot.load_genomes().
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", default=None, help="population snapshot (.pkl) saved from the viewer")
    p.add_argument("--fresh-types", default="lstm,mlp", help="brain types to test with fresh genomes (no snapshot)")
    p.add_argument(
        "--benchmark",
        default="food-v1",
        help="arena: food-v1, patch-v1/v2, water-v1/v2, cue-v1 (food/poison reversal), or flip-v1 (motor axis flip)",
    )
    p.add_argument("--seeds", type=int, default=32, help="number of benchmark seeds")
    p.add_argument(
        "--steps", type=int, default=None, help="steps per arena (default: the benchmark ARENA_STEPS, else 400)"
    )
    p.add_argument("--agents-per-type", type=int, default=16, help="agents tested for each brain type")
    p.add_argument("--batch", type=int, default=64, help="arenas run in parallel")
    p.add_argument("--out", default=None, help="results path (default: runs/bench-<time>/results.json)")
    p.add_argument(
        "--save-genomes",
        type=int,
        default=0,
        metavar="N",
        help="with --snapshot: save the genomes of the N scored agents with the most food to genomes.npz "
        "(only scored agents count; use --agents-per-type 64 to score all of them)",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.save_genomes < 0 or (args.save_genomes and not args.snapshot):
        print("--save-genomes needs --snapshot and a number of at least 1", file=sys.stderr)
        return 2
    import jax

    from evolutionary_neural_networks.bench.arena import BENCHMARKS, STEPS, arena_config

    if args.benchmark not in BENCHMARKS:
        print(f"unknown benchmark {args.benchmark!r}; known: {sorted(BENCHMARKS)}", file=sys.stderr)
        return 2
    if args.steps is None:  # sentinel: the benchmark carries its own episode length when it sets ARENA_STEPS
        args.steps = int(BENCHMARKS[args.benchmark].get("ARENA_STEPS", STEPS))
    from evolutionary_neural_networks.bench.score import Scorer, format_table

    ws = None
    if args.snapshot:
        from evolutionary_neural_networks import snapshot

        data = snapshot.load(args.snapshot)
        source_config, source_types = data["config"], tuple(data["brain_types"])
        ws = data["world_state"]
        try:
            arena_config(source_config, args.benchmark)
        except ValueError as e:
            print(f"{args.snapshot}: {e}", file=sys.stderr)
            return 2
        if not data.get("shares") and "type" not in ws.agent_states.genome_params:
            print(f"{args.snapshot}: not a mixed-brain population; the benchmark needs one", file=sys.stderr)
            return 2
        source = {"snapshot": str(args.snapshot), "meta": data["meta"]}
    else:
        from evolutionary_neural_networks.world.config import food_world_config

        source_config = food_world_config(num_agents=64, map_size=64)
        source_types = tuple(t.strip() for t in args.fresh_types.split(",") if t.strip())
        source = {"fresh": list(source_types)}

    scorer = Scorer(
        source_config, source_types, args.seeds, args.steps, args.agents_per_type, args.batch, args.benchmark
    )
    if source_config.get("FOOD_AMOUNT") != scorer.arena.config["FOOD_AMOUNT"]:
        print(f"note: agents evolved with FOOD_AMOUNT={source_config.get('FOOD_AMOUNT')}, "
              f"but {args.benchmark} uses {scorer.arena.config['FOOD_AMOUNT']}")  # fmt: skip
    print(f"{args.benchmark}: up to {args.agents_per_type} agents per type + references x {args.seeds} seeds "
          f"x {args.steps} steps (batches of {args.batch}); devices {jax.devices()}")  # fmt: skip
    out = scorer.score(ws, np.random.default_rng(0))
    out["source"] = {**source, "agents": out["agents"]} if ws is not None else source

    path = pathlib.Path(args.out or f"runs/bench-{time.strftime('%Y%m%d-%H%M%S')}/results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("\n" + format_table(out["groups"]))
    print(f"\n{out['elapsed_sec']:.0f} s. Results: {path}")
    if args.save_genomes:
        saved = save_best_genomes(data, out, args.save_genomes, path.with_name("genomes.npz"), str(args.snapshot))
        print(f"Genomes of the best {len(saved['agents'])} agents: {saved['path']}")
    return 0


def save_best_genomes(data: dict, results: dict, n: int, path, source: str) -> dict:
    """Saves the genomes of the n agents in results["per_agent"] with the most food; returns {path, agents}."""
    import jax

    from evolutionary_neural_networks import snapshot

    best = sorted(results["per_agent"], key=lambda a: a["food"], reverse=True)[:n]
    slots = np.array([a["slot"] for a in best], dtype=np.int64)
    genomes = jax.tree.map(lambda x: np.asarray(x)[slots], data["world_state"].agent_states.genome_params)
    meta = {"source": source, "step": data["meta"].get("step"), "benchmark": results["benchmark"]}
    meta["seeds"] = results["seeds"]
    written = snapshot.save_genomes(
        path, data["config"], data["brain_types"], genomes, best, shares=data.get("shares"), meta=meta
    )
    return {"path": written, "agents": best}


if __name__ == "__main__":
    sys.exit(main())
