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

METRICS = ("food", "steps_alive", "food_first_half", "food_second_half", "final_energy")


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


def summarize(values: np.ndarray) -> dict:
    """Mean, standard deviation, and a normal 95% confidence interval of the mean."""
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * std / np.sqrt(n) if n > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": [mean - half, mean + half], "n": n}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """a - b on the same seeds (both arrays: one value per seed)."""
    return summarize(a - b)


def pick_agents(world_state, brain_types, per_type: int, rng: np.random.Generator) -> dict[str, list[int]]:
    """Indexes of up to `per_type` living agents of each brain type, chosen at random."""
    a = world_state.agent_states
    alive = np.asarray(a.alive)
    types = np.asarray(a.genome_params["type"])
    picked = {}
    for t, name in enumerate(brain_types):
        idx = np.flatnonzero(alive & (types == t))
        picked[name] = sorted(rng.choice(idx, size=min(per_type, len(idx)), replace=False).tolist())
    return picked


def main(argv=None) -> int:
    args = parse_args(argv)
    import jax

    from evolutionary_neural_networks.bench.arena import (
        ARENA,
        BENCHMARK,
        REFERENCE_BRAINS,
        SEED_OFFSET,
        Arena,
        arena_config,
    )

    rng = np.random.default_rng(0)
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
        picked = pick_agents(ws, source_types, args.agents_per_type, rng)
        source = {"snapshot": str(args.snapshot), "meta": data["meta"], "agents": picked}
    else:
        from evolutionary_neural_networks.world.config import food_world_config

        source_config = food_world_config(num_agents=64, map_size=64)
        source_types = tuple(t.strip() for t in args.fresh_types.split(",") if t.strip())
        ws, picked = None, {name: list(range(args.agents_per_type)) for name in source_types}
        source = {"fresh": list(source_types)}

    arena = Arena(source_config, source_types, steps=args.steps)
    if source_config.get("FOOD_AMOUNT") != ARENA["FOOD_AMOUNT"]:
        print(f"note: agents evolved with FOOD_AMOUNT={source_config.get('FOOD_AMOUNT')}, "
              f"but {BENCHMARK} uses {ARENA['FOOD_AMOUNT']}")  # fmt: skip
    groups: list[tuple[str, int]] = []  # (group name, agent index or -1)
    genomes = []
    for name in source_types:
        for i in picked[name]:
            template = arena.template(jax.random.PRNGKey(10_000 + len(genomes)))
            params = None
            if ws is not None:
                params = jax.tree.map(lambda x, i=i: x[i], ws.agent_states.genome_params["params"])
            genomes.append(arena.genome(name, template, params))
            groups.append((name, i))
    template = arena.template(jax.random.PRNGKey(0))
    for ref in REFERENCE_BRAINS:
        genomes.append(arena.genome(ref, template))
        groups.append((ref, -1))

    seeds = list(range(args.seeds))
    print(f"{BENCHMARK}: {len(genomes)} genomes x {len(seeds)} seeds x {args.steps} steps "
          f"({len(genomes) * len(seeds)} arenas, batches of {args.batch}); devices {jax.devices()}")  # fmt: skip
    t0 = time.perf_counter()
    res = arena.run(genomes, seeds, batch=args.batch)
    elapsed = time.perf_counter() - t0

    # results[metric] has shape (genomes, seeds); a group's per-seed value is the mean over its agents.
    table = {m: getattr(res, m).reshape(len(genomes), len(seeds)) for m in METRICS}
    names = list(source_types) + [r for r in REFERENCE_BRAINS if r not in source_types]
    per_seed = {}
    for name in names:
        rows = [k for k, (g, _) in enumerate(groups) if g == name]
        if rows:
            per_seed[name] = {m: table[m][rows].mean(axis=0) for m in METRICS}
    out = {
        "benchmark": BENCHMARK,
        "arena": ARENA,
        "steps": args.steps,
        "seeds": [SEED_OFFSET + s for s in seeds],
        "source": source,
        "elapsed_sec": round(elapsed, 1),
        "groups": {},
    }
    rand, greedy = per_seed["random"]["food"], per_seed["greedy"]["food"]
    for name, vals in per_seed.items():
        entry = {m: summarize(vals[m]) for m in METRICS}
        span = greedy.mean() - rand.mean()
        entry["skill"] = (vals["food"].mean() - rand.mean()) / span if span > 0 else None
        entry["food_vs_random"] = paired(vals["food"], rand)
        entry["food_vs_greedy"] = paired(vals["food"], greedy)
        entry["agents"] = sum(1 for g, _ in groups if g == name)
        out["groups"][name] = entry

    path = pathlib.Path(args.out or f"runs/bench-{time.strftime('%Y%m%d-%H%M%S')}/results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))

    print(f"\n{'brain':<8} {'agents':>6} {'food':>14} {'alive steps':>12} {'skill':>6}  food 1st->2nd half")
    for name, e in out["groups"].items():
        f, a = e["food"], e["steps_alive"]
        skill = "-" if e["skill"] is None else f"{e['skill']:.2f}"
        halves = f"{e['food_first_half']['mean']:.1f} -> {e['food_second_half']['mean']:.1f}"
        print(f"{name:<8} {e['agents']:>6} {f['mean']:>7.1f} ±{f['ci95'][1] - f['mean']:<5.1f} "
              f"{a['mean']:>12.0f} {skill:>6}  {halves}")  # fmt: skip
    print(f"\n{elapsed:.0f} s. Results: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
