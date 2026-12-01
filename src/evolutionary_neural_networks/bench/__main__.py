"""Run the food-v1 benchmark.

    python -m evolutionary_neural_networks.bench --snapshot runs/viewer-.../snapshots/X.pkl
    python -m evolutionary_neural_networks.bench            # fresh (unevolved) genomes of each type

Scores agents from a saved population (or fresh random genomes) and the reference brains (random, still,
greedy) on the same seeds, and writes results.json. The main score is food eaten in the arena; "skill" is
that score placed between random (0) and greedy (1).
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
    p.add_argument("--seeds", type=int, default=32, help="number of benchmark seeds")
    p.add_argument("--steps", type=int, default=400, help="steps per arena")
    p.add_argument("--agents-per-type", type=int, default=16, help="agents tested for each brain type")
    p.add_argument("--batch", type=int, default=64, help="arenas run in parallel")
    p.add_argument("--out", default=None, help="results path (default: runs/bench-<time>/results.json)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import jax

    from evolutionary_neural_networks.bench.arena import BENCHMARK, arena_config
    from evolutionary_neural_networks.bench.score import Scorer, format_table

    ws = None
    if args.snapshot:
        from evolutionary_neural_networks import snapshot

        data = snapshot.load(args.snapshot)
        source_config, source_types = data["config"], tuple(data["brain_types"])
        ws = data["world_state"]
        try:
            arena_config(source_config)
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

    scorer = Scorer(source_config, source_types, args.seeds, args.steps, args.agents_per_type, args.batch)
    if source_config.get("FOOD_AMOUNT") != scorer.arena.config["FOOD_AMOUNT"]:
        print(f"note: agents evolved with FOOD_AMOUNT={source_config.get('FOOD_AMOUNT')}, "
              f"but {BENCHMARK} uses {scorer.arena.config['FOOD_AMOUNT']}")  # fmt: skip
    print(f"{BENCHMARK}: up to {args.agents_per_type} agents per type + references x {args.seeds} seeds "
          f"x {args.steps} steps (batches of {args.batch}); devices {jax.devices()}")  # fmt: skip
    out = scorer.score(ws, np.random.default_rng(0))
    out["source"] = {**source, "agents": out["agents"]} if ws is not None else source

    path = pathlib.Path(args.out or f"runs/bench-{time.strftime('%Y%m%d-%H%M%S')}/results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("\n" + format_table(out["groups"]))
    print(f"\n{out['elapsed_sec']:.0f} s. Results: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
