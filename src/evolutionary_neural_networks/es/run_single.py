"""Runs the single-benchmark ES loop and its validation scoring helpers."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np

from evolutionary_neural_networks.es.cli import resume_state


def _skill(food: np.ndarray, rand: float, greedy: float) -> np.ndarray:
    span = greedy - rand
    return (food - rand) / span if span > 0 else np.full_like(food, np.nan, dtype=np.float64)


def _finite(x: float) -> float | None:
    v = float(x)
    return v if np.isfinite(v) else None


def _fmt(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "n/a"


def _ref_food(arena, seeds: list[int], batch: int) -> dict[str, float]:
    import jax

    names = ("random", "greedy", "forager")
    template = arena.template(jax.random.PRNGKey(0))
    ref_genomes = [arena.genome(ref, template) for ref in names]
    if arena.num_alive > 1:
        groups = [[g] * arena.num_alive for g in ref_genomes]
        food = arena.run_group(groups, seeds, batch=batch).food.reshape(len(names), len(seeds), arena.num_alive)
        return {n: float(food[i].mean()) for i, n in enumerate(names)}
    food = arena.run(ref_genomes, seeds, batch=batch).food.reshape(len(names), len(seeds))
    return {n: float(food[i].mean()) for i, n in enumerate(names)}


def _eval_held_out(args, config, off_fn, bench_seeds, top_params, row_dict, meta_dict) -> None:
    if not args.held_out:
        return
    from evolutionary_neural_networks.bench.arena import Arena, food_spawned
    from evolutionary_neural_networks.es.search import ArenaSearch

    ho_search = ArenaSearch(config, args.brain, steps=args.steps, batch=args.batch, benchmark=args.held_out)
    ho_ref_arena = Arena(config, (args.brain,), steps=args.steps, benchmark=args.held_out)
    ho_sp = food_spawned(ho_ref_arena.config, args.steps)
    ho_refs = _ref_food(ho_ref_arena, bench_seeds, min(args.batch, 256))
    ho_f = ho_search.food(top_params, bench_seeds).mean(axis=1)
    ho_sh = ho_f / ho_sp if ho_sp > 0 else np.zeros_like(ho_f)
    row_dict["held_out_benchmark"] = args.held_out
    row_dict["held_out_food_rank0"] = float(ho_f[0])
    row_dict["held_out_food_top"] = float(ho_f.mean())
    row_dict["held_out_share_top"] = float(ho_sh.mean())
    row_dict["held_out_forager"] = ho_refs["forager"]
    ho_off_str = ""
    if off_fn is not None:
        ho_off = ho_search.food(off_fn(top_params), bench_seeds).mean(axis=1)
        row_dict["held_out_food_top_learning_off"] = float(ho_off.mean())
        row_dict["held_out_share_top_learning_off"] = float(ho_off.mean() / ho_sp) if ho_sp > 0 else 0.0
        ho_off_str = f", off {row_dict['held_out_food_top_learning_off']:.1f}"
    meta_dict["held_out"] = {
        "benchmark": args.held_out,
        "food_spawned": ho_sp,
        "references": ho_refs,
        "food_top": row_dict["held_out_food_top"],
        "share_top": row_dict["held_out_share_top"],
    }
    print(
        f"held-out {args.held_out} (seeds 0..{args.bench_seeds - 1}; forager {ho_refs['forager']:.1f}): "
        f"rank0 {row_dict['held_out_food_rank0']:.1f}, top {args.bench_top} "
        f"{row_dict['held_out_food_top']:.1f} ({100.0 * row_dict['held_out_share_top']:.1f}%){ho_off_str}",
        flush=True,
    )


_CTX_FIELDS = (
    "scorer spawned group_mult refs_val rand_val greedy_val forager_val args config search out "
    "val_seeds bench_seeds off_fn growing_size race_seeds"
).split()


def _single_setup(
    args, config, benchmarks, search, out, val_seeds, bench_seeds, reserve, source, off_fn, growing_size, race_seeds
):
    from evolutionary_neural_networks.bench.arena import food_spawned
    from evolutionary_neural_networks.bench.score import Scorer
    from evolutionary_neural_networks.es.search import race_kept_count

    scorer = Scorer(config, (args.brain,), seeds=args.bench_seeds, steps=args.steps, benchmark=benchmarks[0])
    spawned = food_spawned(scorer.arena.config, args.steps)
    group_mult = float(scorer.arena.num_alive)
    refs_val = _ref_food(scorer.arena, val_seeds, scorer.batch)
    rand_val, greedy_val, forager_val = refs_val["random"], refs_val["greedy"], refs_val["forager"]
    cross_str = f", crossover {args.crossover_rate} (ov>={args.crossover_overlap})" if args.crossover_rate > 0 else ""
    seed_str = (
        f"seed racing {race_seeds[0]} then {race_seeds[1]} seeds "
        f"(top {race_kept_count(args.population)} kept; --seeds ignored)"
        if race_seeds is not None
        else f"{args.seeds} seeds"
    )
    print(
        f"{args.population} {args.brain} genomes ({source}), {args.elites} elites (reserve {reserve}), "
        f"{seed_str}, mutation {args.mut_std}{cross_str}; "
        f"{benchmarks[0]} (n={scorer.arena.num_alive}) "
        f"val random {rand_val:.1f}, forager {forager_val:.1f} ({100.0 * forager_val * group_mult / spawned:.1f}%)"
    )
    values = locals().copy()
    return SimpleNamespace(**{name: values[name] for name in _CTX_FIELDS})


def _score_top_values(ctx, pop, g, row):
    from evolutionary_neural_networks.es.search import take

    top = take(pop, g.order[: ctx.args.bench_top])
    eval_food = ctx.search.food_mixed if ctx.args.group_mode == "mixed" else ctx.search.food
    food = eval_food(top, ctx.val_seeds).mean(axis=1)
    share = food * ctx.group_mult / ctx.spawned if ctx.spawned > 0 else np.zeros_like(food)
    skill = _skill(food, ctx.rand_val, ctx.greedy_val)  # deprecated greedy-normalized score
    row.update(
        food_rank0=float(food[0]),
        food_best=float(food.max()),
        food_top=float(food.mean()),
        share_rank0=float(share[0]),
        share_top=float(share.mean()),
        val_forager=ctx.forager_val,
        skill_rank0=_finite(skill[0]),
        skill_best=_finite(skill.max()),
        skill_top=_finite(skill.mean()),
    )
    if ctx.off_fn is not None:  # the same genomes with all learning off: what learning adds
        f_off = eval_food(ctx.off_fn(top), ctx.val_seeds).mean(axis=1)
        row["food_top_learning_off"] = float(f_off.mean())
        row["share_top_learning_off"] = float(f_off.mean() * ctx.group_mult / ctx.spawned) if ctx.spawned > 0 else 0.0
        row["skill_top_learning_off"] = _finite(_skill(f_off, ctx.rand_val, ctx.greedy_val).mean())
    if ctx.args.brain == "growing":
        c_top, h_top = ctx.growing_size(top)
        row["conns_top_mean"] = float(np.asarray(c_top).mean())
        row["conns_top_max"] = float(np.asarray(c_top).max())
        row["hidden_top_mean"] = float(np.asarray(h_top).mean())
        row["hidden_top_max"] = float(np.asarray(h_top).max())
    off = (
        f", off {row['food_top_learning_off']:.1f} ({100.0 * row['share_top_learning_off']:.1f}%)"
        if "food_top_learning_off" in row
        else ""
    )
    size_str = (
        f", conns {row['conns_top_mean']:.1f}, hid {row['hidden_top_mean']:.1f}" if "conns_top_mean" in row else ""
    )
    return top, eval_food, off, size_str, food, share, skill


def _build_top_meta(ctx, pop, g, fit, food, share, skill, gen, next_seed):
    from evolutionary_neural_networks.bench.arena import SEED_OFFSET
    from evolutionary_neural_networks.es.search import take

    elites = take(pop, g.order[: ctx.args.elites])
    agents = [{"rank": i, "fitness": float(fit[i])} for i in range(ctx.args.elites)]
    for i, (fv, sh, s) in enumerate(zip(food, share, skill, strict=True)):
        agents[i]["val_food"] = float(fv)
        agents[i]["food"] = float(fv)
        agents[i]["food_share"] = float(sh)
        agents[i]["val_skill"] = _finite(s)
        agents[i]["skill"] = _finite(s)
    genome = {"type": np.zeros(ctx.args.elites, np.int32), "params": {ctx.args.brain: elites}}
    meta = {
        "search": str(ctx.out),
        "generation": gen,
        "next_train_seed": next_seed,
        "benchmark": ctx.args.benchmark,
        "food_spawned": ctx.spawned,
        "val_seeds": [SEED_OFFSET + s for s in ctx.val_seeds],
        "val_references": ctx.refs_val,
    }
    if ctx.race_seeds is not None:
        meta["race_seeds"] = list(ctx.race_seeds)
        meta["race_kept"] = int(len(g.kept_indices)) if g.kept_indices is not None else None
    return genome, agents, meta


def _race_row(row, g, seeds_gen, stage2_seeds, race_seeds) -> None:
    if race_seeds is not None and g.stage1_fitness is not None and g.stage2_fitness is not None:
        row.update(
            # fitness_mean is the stage-1 mean over the whole population, so raced and
            # unraced runs stay comparable; the blended fitness array would mix the
            # stage-2 scores of the kept genomes with stage-1 scores of the rest.
            fitness_mean=float(np.mean(g.stage1_fitness)),
            stage1_mean=float(np.mean(g.stage1_fitness)),
            stage1_max=float(np.max(g.stage1_fitness)),
            stage2_mean=float(np.nanmean(g.stage2_fitness)),
            stage2_max=float(np.nanmax(g.stage2_fitness)),
            stage1_seeds=len(seeds_gen),
            stage2_seeds=len(stage2_seeds),
            race_kept=int(len(g.kept_indices)),
        )


def _final_values(ctx, top, agents, row, meta, eval_food, search) -> None:
    from evolutionary_neural_networks.bench.arena import SEED_OFFSET

    refs_b = _ref_food(ctx.scorer.arena, ctx.bench_seeds, ctx.scorer.batch)
    rand_b, greedy_b, forager_b = refs_b["random"], refs_b["greedy"], refs_b["forager"]
    b_food = eval_food(top, ctx.bench_seeds).mean(axis=1)
    b_share = b_food * ctx.group_mult / ctx.spawned if ctx.spawned > 0 else np.zeros_like(b_food)
    b_skill = _skill(b_food, rand_b, greedy_b)
    row.update(
        bench_food_rank0=float(b_food[0]),
        bench_food_best=float(b_food.max()),
        bench_food_top=float(b_food.mean()),
        bench_share_rank0=float(b_share[0]),
        bench_share_top=float(b_share.mean()),
        bench_forager=forager_b,
        bench_skill_rank0=_finite(b_skill[0]),
        bench_skill_best=_finite(b_skill.max()),
        bench_skill_top=_finite(b_skill.mean()),
    )
    if ctx.off_fn is not None:
        bf_off = eval_food(ctx.off_fn(top), ctx.bench_seeds).mean(axis=1)
        row["bench_food_top_learning_off"] = float(bf_off.mean())
        row["bench_share_top_learning_off"] = (
            float(bf_off.mean() * ctx.group_mult / ctx.spawned) if ctx.spawned > 0 else 0.0
        )
        row["bench_skill_top_learning_off"] = _finite(_skill(bf_off, rand_b, greedy_b).mean())
    for i, (fv, sh, s) in enumerate(zip(b_food, b_share, b_skill, strict=True)):
        agents[i]["food"] = float(fv)
        agents[i]["food_share"] = float(sh)
        agents[i]["skill"] = _finite(s)
    meta["seeds"] = [SEED_OFFSET + s for s in ctx.bench_seeds]
    meta["references"] = refs_b
    b_off = (
        f", off {row['bench_food_top_learning_off']:.1f} ({100.0 * row['bench_share_top_learning_off']:.1f}%)"
        if "bench_food_top_learning_off" in row
        else ""
    )
    print(
        f"final {ctx.args.benchmark} (held-out seeds 0..{ctx.args.bench_seeds - 1}; random {rand_b:.1f}, "
        f"forager {forager_b:.1f} [{100.0 * forager_b * ctx.group_mult / ctx.spawned:.1f}%]): "
        f"rank0 {row['bench_food_rank0']:.1f} ({100.0 * row['bench_share_rank0']:.1f}%), "
        f"top {ctx.args.bench_top} {row['bench_food_top']:.1f} ({100.0 * row['bench_share_top']:.1f}%)"
        f"{b_off}",
        flush=True,
    )


def _score_final(ctx, config, top, agents, row, meta, eval_food, search) -> None:
    _final_values(ctx, top, agents, row, meta, eval_food, search)
    _eval_held_out(ctx.args, config, ctx.off_fn, ctx.bench_seeds, top, row, meta)


def _best_so_far(out):
    from evolutionary_neural_networks import snapshot

    if (out / "genomes-best.npz").exists():
        bmeta = snapshot.load_genomes(out / "genomes-best.npz").get("meta", {})
        return float(bmeta.get("best_val_score", -np.inf)), int(bmeta.get("best_generation", -1))
    return -np.inf, -1


def _next_seeds(args, race_seeds, next_seed):
    from evolutionary_neural_networks.es.search import race_seed_sets, train_seeds

    if race_seeds is None:
        return train_seeds(next_seed, args.seeds), None, next_seed + args.seeds
    return race_seed_sets(next_seed, race_seeds)


def _print_val_line(args, fit, row, off, size_str, forager_val, gen) -> None:
    print(
        f"gen {gen + 1}: fit best {fit[0]:.1f}, mean {row['fitness_mean']:.1f}; "
        f"{args.benchmark} val rank0 {row['food_rank0']:.1f} ({100.0 * row['share_rank0']:.1f}%), "
        f"top {args.bench_top} {row['food_top']:.1f} ({100.0 * row['share_top']:.1f}%)"
        f"{off}{size_str} | forager {forager_val:.1f} ({row['sec']:.0f} s)",
        flush=True,
    )


def _save_generation(out, config, brain, genome, agents, meta, row, best_val, best_gen, gen):
    from evolutionary_neural_networks import snapshot

    snapshot.save_genomes(out / "genomes.npz", config, [brain], genome, agents, meta=meta)
    if row["food_top"] > best_val:
        best_val = row["food_top"]
        best_gen = gen
        best_meta = {**meta, "best_val_score": float(best_val), "best_generation": gen}
        snapshot.save_genomes(out / "genomes-best.npz", config, [brain], genome, agents, meta=best_meta)
    return best_val, best_gen


def _bench_step(ctx, pop, g, fit, row, gen, next_seed, last, best_val, best_gen):
    top, eval_food, off, size_str, food, share, skill = _score_top_values(ctx, pop, g, row)
    genome, agents, meta = _build_top_meta(ctx, pop, g, fit, food, share, skill, gen, next_seed)
    _print_val_line(ctx.args, fit, row, off, size_str, ctx.forager_val, gen)
    if last:
        _score_final(ctx, ctx.config, top, agents, row, meta, eval_food, ctx.search)
    return _save_generation(ctx.out, ctx.config, ctx.args.brain, genome, agents, meta, row, best_val, best_gen, gen)


def _run_single(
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
    rng,
    race_seeds,
) -> int:
    import jax

    ctx = _single_setup(
        args, config, benchmarks, search, out, val_seeds, bench_seeds, reserve, source, off_fn, growing_size, race_seeds
    )
    t0 = time.perf_counter()
    first, next_seed = resume_state(args)
    rng = jax.random.fold_in(rng, first)
    best_val, best_gen = _best_so_far(out)
    with open(out / "log.jsonl", "a") as log:
        for gen in range(first, first + args.generations):
            rng, rng_gen = jax.random.split(rng)
            seeds_gen, stage2_seeds, next_seed = _next_seeds(args, race_seeds, next_seed)
            g = search.step(
                rng_gen,
                pop,
                seeds_gen,
                args.elites,
                args.mut_std,
                reserve=reserve,
                crossover_rate=args.crossover_rate,
                crossover_overlap=args.crossover_overlap,
                race_stage2_seeds=stage2_seeds,
            )
            fit = g.fitness[g.order]
            row = {"generation": gen, "fitness_max": fit[0], "fitness_elites": fit[: args.elites].mean(),
                   "fitness_mean": fit.mean(), "sec": round(time.perf_counter() - t0, 1)}  # fmt: skip
            _race_row(row, g, seeds_gen, stage2_seeds, race_seeds)
            last = gen == first + args.generations - 1
            if (gen + 1) % args.bench_every == 0 or last:
                best_val, best_gen = _bench_step(ctx, pop, g, fit, row, gen, next_seed, last, best_val, best_gen)
            log.write(json.dumps({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()}) + "\n")
            log.flush()
            pop = g.params
    print(
        f"done: {args.generations} generations in {(time.perf_counter() - t0) / 60:.1f} min. Genomes: "
        f"{out / 'genomes.npz'} (best val gen {best_gen + 1}: {best_val:.1f} in {out / 'genomes-best.npz'})"
    )
    return 0
