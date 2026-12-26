"""Compare physics implementations and measure movement and fluid solver costs on the Gate 5 workload.

`gate5_speed.py` selects a probe with a flag. The helpers that both files use are here too.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.world import run_steps
from sim import native
from sim.fluids.flow import flow_pass
from sim.physics.move import idle_move_blocks
from sim.step import DEFAULT_PASS_RATES, rate_cycle_period


def world_genomes(genomes, groups: int, seeds: int, agents: int):
    """Expand `(pop, ...)` genomes to `(worlds, agents, ...)` per group and seed."""
    worlds = groups * seeds

    def expand(x):
        shaped = x.reshape(groups, agents, *x.shape[1:])
        tiled = jnp.broadcast_to(shaped[:, None], (groups, seeds, agents, *x.shape[1:]))
        return tiled.reshape(worlds, agents, *x.shape[1:])

    return jax.tree.map(expand, genomes)


def timed(fn, *fn_args):
    """Run `fn`, block until ready, and return `(result, elapsed seconds)`."""
    start = time.perf_counter()
    out = fn(*fn_args)
    jax.block_until_ready(out)
    return out, time.perf_counter() - start


def compile_executable(fn, *inputs):
    """Time lowering and compilation separately from warmup and device execution."""
    jax.block_until_ready(inputs)
    start = time.perf_counter()
    execute = fn.lower(*inputs).compile()
    elapsed = time.perf_counter() - start
    analysis = execute.memory_analysis()
    return execute, elapsed, analysis.temp_size_in_bytes if analysis else None


def generation_stats(args, worlds, samples):
    """Use the median latency for rates and the mean for the Gate 5 projection."""
    if not np.isfinite(samples).all() or min(samples) <= 0:
        raise ValueError("generation times must be finite and positive")
    q1, median, q3 = map(float, np.percentile(samples, [25, 50, 75]))
    mean = float(np.mean(samples))
    projected = mean * args.target_gens / 60
    world_steps = worlds * args.steps
    return {
        "generation_s": samples,
        "mean_gen_s": mean,
        "median_gen_s": median,
        "iqr_gen_s": q3 - q1,
        "generations_per_sec": 1 / median,
        "world_steps_per_gen": world_steps,
        "world_steps_per_sec": world_steps / median,
        "projected_minutes": projected,
        "meets_bar_on_this_device": projected <= args.bar_minutes,
    }


def emit_report(args, report):
    report["architecture"] = args.architecture
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return report


def movement_activity(ctx, args):
    """Probe every offset on the same snapshots at the start of each pass cycle.

    A shifted block can have different neighbors. Counts describe independent
    predictions for each phase, never permission to sleep across ticks.
    """
    # A pass at rate r takes 8*r ticks to visit each offset before the schedule can restart at zero.
    period = 8 * rate_cycle_period(DEFAULT_PASS_RATES)
    stride = period // math.gcd(period, args.physics_ticks)
    genomes = world_genomes(ctx.genomes, ctx.groups, args.seeds, args.agents_per_world)

    def sample(state, genome):
        def body(current, _):
            def active_count(phase):
                return jnp.sum(~idle_move_blocks(current.cells, ctx.chem, phase))

            counts = jax.vmap(active_count)(jnp.arange(8))
            following, _ = run_steps(current, genome, ctx.chem, ctx.brain, ctx.config, stride, rate_start_tick=0)
            return following, counts

        return jax.lax.scan(body, state, None, length=math.ceil(args.steps / stride))[1]

    counts = np.asarray(jax.jit(jax.vmap(sample))(ctx.states, genomes))
    blocks = math.prod(args.grid) // 8
    batch = counts.sum(axis=0) / (ctx.worlds * blocks)
    report = {
        "device": jax.devices()[0].device_kind,
        "parallel_actions": args.parallel_actions,
        "grid": args.grid,
        "pop": args.pop,
        "seeds": args.seeds,
        "agents_per_world": args.agents_per_world,
        "worlds": ctx.worlds,
        "steps": args.steps,
        "physics_ticks": args.physics_ticks,
        "snapshot_stride_steps": stride,
        "snapshots": len(batch),
        "blocks_per_world": blocks,
        "mean_active_fraction_by_phase": batch.mean(axis=0).tolist(),
        "max_active_fraction_by_phase": batch.max(axis=0).tolist(),
        "mean_idle_fraction": float(1 - batch.mean()),
        "note": "All offsets independently sampled before agent actions. No movement skipped.",
    }
    return emit_report(args, report)


def compare_generations(ctx, args):
    """Alternate execution order and advance a single population after exact fitness checks."""
    if args.compare:
        paths = {"jax": ctx.evaluator(replace(ctx.config, cuda_passes=())), "cuda": ctx.eval_gen}
    else:
        sparse = ctx.evaluator(replace(ctx.config, move_capacity=args.compare_move))
        paths = {"full": ctx.eval_gen, "sparse": sparse}
    reference, candidate = paths
    genomes = ctx.genomes
    master = jax.random.PRNGKey(12345)
    results: dict[str, dict[str, Any]] = {}
    compiled = {}
    for n in range(args.gens + 1):
        start = time.perf_counter()
        master, key = jax.random.split(master)
        inputs = (ctx.states, world_genomes(genomes, ctx.groups, args.seeds, args.agents_per_world))
        jax.block_until_ready((master, key, inputs))
        prepare_s = time.perf_counter() - start
        scores = {}
        times = {}
        for name in paths if n % 2 else reversed(paths):
            if n == 0:
                with native.reference() if name == "jax" else nullcontext():
                    compiled[name], compile_s, temporary_bytes = compile_executable(paths[name], *inputs)
                results[name] = {
                    "compile_s": compile_s,
                    "temporary_bytes": temporary_bytes,
                    "generation_s": [],
                }
            scores[name], times[name] = timed(compiled[name], *inputs)
        np.testing.assert_array_equal(scores[reference], scores[candidate], strict=True)
        if not np.isfinite(np.asarray(scores[reference])).all():
            raise ValueError("both evaluators returned nonfinite fitness")
        start = time.perf_counter()
        genomes = jax.block_until_ready(ctx.evolve_gen(genomes, ctx.reduce_fitness(scores[reference]), key))
        evolve_s = time.perf_counter() - start
        if n:
            for name in paths:
                results[name]["generation_s"].append(prepare_s + times[name] + evolve_s)
    for path in results.values():
        path.update(generation_stats(args, ctx.worlds, path["generation_s"]))
        path["median_s"] = path.pop("median_gen_s")
    return _comparison_report(ctx, args, results, results[reference]["median_s"] / results[candidate]["median_s"])


def _comparison_report(ctx, args, results, speedup):
    report = {
        "device": jax.devices()[0].device_kind,
        "jax_version": jax.__version__,
        "combined_peak_bytes": (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
        "agents_per_world": args.agents_per_world,
        "gens_timed": args.gens,
        "parallel_actions": args.parallel_actions,
        "cuda_passes": args.cuda_passes,
        "target_gens": args.target_gens,
        "bar_minutes": args.bar_minutes,
        "speedup": speedup,
        "fitness_exact": True,
        "grid": args.grid,
        "worlds": ctx.worlds,
        "pop": args.pop,
        "seeds": args.seeds,
        "steps": args.steps,
        "physics_ticks": args.physics_ticks,
        "capacity": args.compare_move,
        "note": "Each sample adds shared preparation and evolution to one evaluation. Fitness checks are untimed.",
        **results,
    }
    return emit_report(args, report)


def flow_cost(ctx):
    """Time matched full-grid movement calls on the initial Gate 5 batch after compilation."""
    keys = jax.random.split(jax.random.key(0), ctx.worlds)
    for iterations, paths in ((0, False), (16, False), (16, True)):

        def tick(c, k, n=iterations, p=paths):
            return flow_pass(c, ctx.chem, k, 0, iterations=n, paths=p)

        run = jax.jit(jax.vmap(tick))
        inputs = ctx.states.cells, keys
        timed(run, *inputs)
        times = [timed(run, *inputs)[1] for _ in range(21)]
        yield float(np.median(times))
