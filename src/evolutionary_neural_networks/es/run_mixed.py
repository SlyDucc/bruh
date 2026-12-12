"""Runs a mixed-benchmark direct-selection search across several arenas."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np

from evolutionary_neural_networks.es.cli import resume_state


def _mixed_header(args, benchmarks, reserve, source, race_seeds) -> None:
    from evolutionary_neural_networks.es.search import race_kept_count

    cross_str = f", crossover {args.crossover_rate} (ov>={args.crossover_overlap})" if args.crossover_rate > 0 else ""
    if race_seeds is not None:
        # Stage counts are rounded up per benchmark at allocation, so the totals a generation
        # actually scores on can exceed the requested counts; the startup line logs the totals.
        k_start = len(benchmarks)
        actual1 = max(1, (race_seeds[0] + k_start - 1) // k_start) * k_start
        actual2 = max(1, (race_seeds[1] + k_start - 1) // k_start) * k_start
        seed_str = (
            f"seed racing {actual1} then {actual2} seeds/gen across {list(benchmarks)} "
            f"(top {race_kept_count(args.population)} kept; --seeds ignored)"
        )
    else:
        seed_str = f"{args.seeds} seeds/gen across {list(benchmarks)}"
    print(
        f"{args.population} {args.brain} genomes ({source}), {args.elites} elites (reserve {reserve}), "
        f"{seed_str}, mutation {args.mut_std}{cross_str}"
    )


def _mixed_gen_seeds(args, benchmarks, race_seeds, next_seed):
    from evolutionary_neural_networks.es.search import train_seeds

    k_b = len(benchmarks)
    stage2_by_b = None
    counts = race_seeds if race_seeds is not None else (args.seeds, 0)
    seeds_by_b = {}
    for b in benchmarks:
        per_b = max(1, (counts[0] + k_b - 1) // k_b)
        seeds_by_b[b] = train_seeds(next_seed, per_b)
        next_seed += per_b
    if race_seeds is not None:
        stage2_by_b = {}
        for b in benchmarks:
            per_b2 = max(1, (counts[1] + k_b - 1) // k_b)
            stage2_by_b[b] = train_seeds(next_seed, per_b2)
            next_seed += per_b2
    return seeds_by_b, stage2_by_b, next_seed


def _mixed_race_row(row, g, seeds_by_b, stage2_by_b, race_seeds) -> None:
    if race_seeds is not None and g.stage1_fitness is not None and g.stage2_fitness is not None:
        row.update(
            # fitness_mean is the stage-1 mean over the whole population (see the
            # single-benchmark path); stage seed counts are the actual totals
            # allocated across benchmarks, rounded up per benchmark.
            fitness_mean=float(np.mean(g.stage1_fitness)),
            stage1_mean=float(np.mean(g.stage1_fitness)),
            stage1_max=float(np.max(g.stage1_fitness)),
            stage2_mean=float(np.nanmean(g.stage2_fitness)),
            stage2_max=float(np.nanmax(g.stage2_fitness)),
            stage1_seeds=sum(len(s) for s in seeds_by_b.values()),
            stage2_seeds=sum(len(s) for s in stage2_by_b.values()),
            race_kept=int(len(g.kept_indices)),
        )


def _mixed_meta(args, pop, g, fit, out, benchmarks, val_seeds, race_seeds, next_seed, gen):
    from evolutionary_neural_networks.bench.arena import SEED_OFFSET
    from evolutionary_neural_networks.es.search import take

    elites = take(pop, g.order[: args.elites])
    agents = [{"rank": i, "fitness": float(fit[i])} for i in range(args.elites)]
    genome = {"type": np.zeros(args.elites, np.int32), "params": {args.brain: elites}}
    meta: dict = {
        "search": str(out),
        "generation": gen,
        "next_train_seed": next_seed,
        "benchmarks": list(benchmarks),
        "val_seeds": [SEED_OFFSET + s for s in val_seeds],
    }
    if race_seeds is not None:
        meta["race_seeds"] = list(race_seeds)
        meta["race_kept"] = int(len(g.kept_indices)) if g.kept_indices is not None else None
    return genome, agents, meta


def _mixed_val(
    args,
    search,
    benchmarks,
    top,
    val_seeds,
    off_fn,
    growing_size,
    row,
    fit,
    pop,
    g,
    out,
    config,
    race_seeds,
    next_seed,
    gen,
):
    from evolutionary_neural_networks.es.search import take

    top = take(pop, g.order[: args.bench_top])
    val_shares, off_shares, parts = [], [], []
    for b in benchmarks:
        f = search.food(top, val_seeds, b).mean(axis=1)
        sh = f / search.spawned[b] if search.spawned[b] > 0 else np.zeros_like(f)
        row[f"val_{b}_food_top"] = float(f.mean())
        row[f"val_{b}_share_top"] = float(sh.mean())
        val_shares.append(float(sh.mean()))
        parts.append(f"{b}={f.mean():.1f}")
        if off_fn is not None:
            fo = search.food(off_fn(top), val_seeds, b).mean(axis=1)
            row[f"val_{b}_food_off"] = float(fo.mean())
            off_shares.append(float(fo.mean() / search.spawned[b]) if search.spawned[b] > 0 else 0.0)
    row["share_top"] = float(np.mean(val_shares))
    if off_shares:
        row["share_top_learning_off"] = float(np.mean(off_shares))
    size_str = ""
    if args.brain == "growing":
        c_top, h_top = growing_size(top)
        row["conns_top_mean"] = float(np.asarray(c_top).mean())
        row["conns_top_max"] = float(np.asarray(c_top).max())
        row["hidden_top_mean"] = float(np.asarray(h_top).mean())
        row["hidden_top_max"] = float(np.asarray(h_top).max())
        size_str = f", conns {row['conns_top_mean']:.1f}, hid {row['hidden_top_mean']:.1f}"
    genome, agents, meta = _mixed_meta(args, pop, g, fit, out, benchmarks, val_seeds, race_seeds, next_seed, gen)
    off_s = f", off {100.0 * row['share_top_learning_off']:.2f}%" if off_shares else ""
    print(
        f"gen {gen + 1}: mean_share {100.0 * row['share_top']:.2f}%{off_s}{size_str} | "
        f"{', '.join(parts)} ({row['sec']:.0f} s)",
        flush=True,
    )
    return genome, agents, meta


def _mixed_final(args, search, benchmarks, top, bench_seeds, off_fn, row, meta, eval_held_out) -> None:
    from evolutionary_neural_networks.bench.arena import SEED_OFFSET

    b_parts = []
    for b in benchmarks:
        bf = search.food(top, bench_seeds, b).mean(axis=1)
        bsh = bf / search.spawned[b] if search.spawned[b] > 0 else np.zeros_like(bf)
        row[f"bench_{b}_food_top"] = float(bf.mean())
        row[f"bench_{b}_share_top"] = float(bsh.mean())
        off_p = ""
        if off_fn is not None:
            bfo = search.food(off_fn(top), bench_seeds, b).mean(axis=1)
            row[f"bench_{b}_food_off"] = float(bfo.mean())
            off_p = f" (off {bfo.mean():.1f})"
        b_parts.append(f"{b}={bf.mean():.1f}{off_p}")
    meta["seeds"] = [SEED_OFFSET + s for s in bench_seeds]
    print(f"final mixed (seeds 0..{args.bench_seeds - 1}): {', '.join(b_parts)}", flush=True)
    eval_held_out(top, row, meta)


def _mixed_best_so_far(out):
    from evolutionary_neural_networks import snapshot

    if (out / "genomes-best.npz").exists():
        bmeta = snapshot.load_genomes(out / "genomes-best.npz").get("meta", {})
        return float(bmeta.get("best_val_score", -np.inf)), int(bmeta.get("best_generation", -1))
    return -np.inf, -1


def _mixed_base_row(g, gen, t0, elites):
    fit = g.fitness[g.order]
    row: dict = {
        "generation": gen,
        "fitness_max": float(fit[0]),
        "fitness_elites": float(fit[:elites].mean()),
        "fitness_mean": float(fit.mean()),
        "sec": round(time.perf_counter() - t0, 1),
    }
    return fit, row


def _save_mixed_generation(out, config, brain, genome, agents, meta, row, best_val, best_gen, gen):
    from evolutionary_neural_networks import snapshot

    snapshot.save_genomes(out / "genomes.npz", config, [brain], genome, agents, meta=meta)
    if row["share_top"] > best_val:
        best_val = row["share_top"]
        best_gen = gen
        best_meta = {**meta, "best_val_score": float(best_val), "best_generation": gen}
        snapshot.save_genomes(out / "genomes-best.npz", config, [brain], genome, agents, meta=best_meta)
    return best_val, best_gen


def _mixed_step(args, search, pop, rng_gen, seeds_by_b, stage2_by_b, reserve):
    return search.step(
        rng_gen,
        pop,
        seeds_by_b,
        args.elites,
        args.mut_std,
        reserve=reserve,
        crossover_rate=args.crossover_rate,
        crossover_overlap=args.crossover_overlap,
        race_stage2_seeds_by_bench=stage2_by_b,
    )


def _mixed_bench(pack, pop, g, fit, row, gen, next_seed, last, best_val, best_gen):
    from evolutionary_neural_networks.es.search import take

    top = take(pop, g.order[: pack.args.bench_top])
    genome, agents, meta = _mixed_val(
        pack.args,
        pack.search,
        pack.benchmarks,
        top,
        pack.val_seeds,
        pack.off_fn,
        pack.growing_size,
        row,
        fit,
        pop,
        g,
        pack.out,
        pack.config,
        pack.race_seeds,
        next_seed,
        gen,
    )
    if last:
        _mixed_final(
            pack.args, pack.search, pack.benchmarks, top, pack.bench_seeds, pack.off_fn, row, meta, pack.eval_held_out
        )
    return _save_mixed_generation(
        pack.out, pack.config, pack.args.brain, genome, agents, meta, row, best_val, best_gen, gen
    )


def _run_mixed(
    args,
    config,
    benchmarks,
    search,
    pop,
    source,
    out,
    val_seeds,
    bench_seeds,
    reserve,
    off_fn,
    growing_size,
    eval_held_out,
    rng,
) -> int:
    import jax

    race_seeds = _mixed_race_seeds(args)
    _mixed_header(args, benchmarks, reserve, source, race_seeds)
    t0 = time.perf_counter()
    first, next_seed = resume_state(args)
    rng = jax.random.fold_in(rng, first)
    best_val, best_gen = _mixed_best_so_far(out)
    pack = SimpleNamespace(
        args=args,
        config=config,
        benchmarks=benchmarks,
        search=search,
        out=out,
        val_seeds=val_seeds,
        bench_seeds=bench_seeds,
        off_fn=off_fn,
        growing_size=growing_size,
        race_seeds=race_seeds,
        eval_held_out=eval_held_out,
    )
    with open(out / "log.jsonl", "a") as log:
        for gen in range(first, first + args.generations):
            rng, rng_gen = jax.random.split(rng)
            seeds_by_b, stage2_by_b, next_seed = _mixed_gen_seeds(args, benchmarks, race_seeds, next_seed)
            g = _mixed_step(args, search, pop, rng_gen, seeds_by_b, stage2_by_b, reserve)
            fit, row = _mixed_base_row(g, gen, t0, args.elites)
            _mixed_race_row(row, g, seeds_by_b, stage2_by_b, race_seeds)
            last = gen == first + args.generations - 1
            if (gen + 1) % args.bench_every == 0 or last:
                best_val, best_gen = _mixed_bench(pack, pop, g, fit, row, gen, next_seed, last, best_val, best_gen)
            log.write(json.dumps({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()}) + "\n")
            log.flush()
            pop = g.params
    print(f"done: {args.generations} generations in {(time.perf_counter() - t0) / 60:.1f} min. Genomes: "
          f"{out / 'genomes.npz'} (best val gen {best_gen + 1}: {100.0 * best_val:.2f}% in "
          f"{out / 'genomes-best.npz'})")  # fmt: skip
    return 0


def _mixed_race_seeds(args):
    from evolutionary_neural_networks.es.search import parse_race_seeds

    return parse_race_seeds(getattr(args, "race_seeds", None))
