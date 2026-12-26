"""Profile individual physics passes and complete scheduled ticks on Gate 5 terrain.

Each sample runs a compiled loop over all worlds from the same starting cells.
A pass runs alone on its own evolving output. Its time includes the loop and
its key schedule. Do not add pass times or treat them as shares of a tick.
The scheduled measurement uses run_ticks with Stage 1 rates and no agents.
With --compare, each changed pass and the full schedule alternate candidate
and JAX runs. Speedup divides the JAX median by the candidate median.
Parity compares every field of the two final warmup states bit for bit.
"""

import argparse
import dataclasses
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matter_physics import native
from matter_physics.cells import Config
from matter_physics.chemistry import compile_catalog
from matter_physics.step import (
    CUDA_PASSES,
    DEFAULT_PASSES,
    configured_passes,
    pass_rates_for_ticks,
    rate_cycle_period,
    run_ticks,
)

from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells
from evolutionary_neural_networks.scenarios.runner import stage1_defaults as sizes

FIRST_SEED = 1000


def parse_args(argv=None):
    """Set batch dimensions and measurement duration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=sizes.POP // sizes.AGENTS_PER_WORLD * sizes.SEEDS)
    parser.add_argument("--grid", type=int, nargs=3, default=sizes.GRID, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--physics-ticks", type=int, default=sizes.PHYSICS_TICKS, help="ticks per step for rate scaling"
    )
    parser.add_argument("--cycles", type=int, default=2, help="complete phase and rate cycles per sample")
    parser.add_argument("--reps", type=int, default=7, help="timed samples after one warmup")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", type=Path, metavar="PATH", help="use the CUDA physics library at PATH")
    parser.add_argument("--cuda-passes", nargs="+", choices=CUDA_PASSES, help="select a subset with --cuda")
    mode.add_argument("--cuda-move", type=Path, metavar="PATH", help="use only movement from the CUDA library")
    parser.add_argument("--compare", action="store_true", help="pair CUDA timings with the full-grid JAX reference")
    parser.add_argument("--out", type=Path, help="also save the JSON report at this path")
    args = parser.parse_args(argv)
    if args.cuda_passes and not args.cuda:
        parser.error("--cuda-passes requires --cuda")
    args.cuda_passes = tuple(args.cuda_passes or CUDA_PASSES) if args.cuda else ()
    if args.cuda_move:
        args.cuda, args.cuda_passes = args.cuda_move, ("move",)
    if args.compare and not args.cuda:
        parser.error("--compare requires --cuda or --cuda-move")
    if min(args.worlds, args.physics_ticks, args.cycles, args.reps) < 1:
        parser.error("--worlds, --physics-ticks, --cycles and --reps must be positive")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("grid dimensions must be even and at least 4")
    return args


def _compile(fn, inputs):
    """Record compilation separately from warmup and timed samples."""
    start = time.perf_counter()
    run = jax.jit(jax.vmap(fn)).lower(*inputs).compile()
    return run, time.perf_counter() - start


def _timings(run, compile_s, samples_ms):
    """Report the cost per batched loop iteration."""
    stats = run.memory_analysis()
    return {
        "compile_s": compile_s,
        "compiler_temp_bytes": stats.temp_size_in_bytes if stats is not None else None,
        "median_ms": statistics.median(samples_ms),
        "samples_ms": samples_ms,
    }


def _mismatched_fields(candidate, reference):
    """Compare bytes so a change to a signed zero or a NaN payload is visible."""
    different = []
    for field in dataclasses.fields(reference):
        left, right = getattr(candidate, field.name), getattr(reference, field.name)
        if left is None or right is None:
            if left is not right:
                different.append(field.name)
        elif (
            left.shape != right.shape
            or left.dtype != right.dtype
            or np.asarray(left).tobytes() != np.asarray(right).tobytes()
        ):
            different.append(field.name)
    return different


def _measure(fn, inputs, calls, reps, reference=None):
    """Warm up each compiled path and reverse the execution order on alternate samples."""
    compiled = [_compile(fn, inputs)]
    if reference is not None:
        with native.reference():
            compiled.append(_compile(reference, inputs))
    outputs = [jax.block_until_ready(run(*inputs)) for run, _ in compiled]
    mismatches = _mismatched_fields(*outputs) if reference is not None else []
    del outputs
    samples = [[] for _ in compiled]
    order = range(len(compiled))
    for rep in range(reps):
        for i in order if rep % 2 == 0 else reversed(order):
            run, _ = compiled[i]
            start = time.perf_counter()
            jax.block_until_ready(run(*inputs))
            samples[i].append(1000 * (time.perf_counter() - start) / calls)
    result = _timings(*compiled[0], samples[0])
    if reference is not None:
        baseline = _timings(*compiled[1], samples[1])
        result.update(
            reference=baseline,
            speedup=baseline["median_ms"] / result["median_ms"],
            parity=not mismatches,
            mismatched_fields=mismatches,
        )
    return result


def _isolated_pass(pass_fn, chem, index, rate, calls):
    """Use the same phases and pass keys as run_tick for the given pass index."""

    def run(cells, key):
        def body(i, current):
            tick = i * rate
            subkey = jax.random.fold_in(key, tick * 16 + index)
            return pass_fn(current, chem, subkey, i % 8)

        return jax.lax.fori_loop(0, calls, body, cells)

    return run


def profile(args):
    """Measure the same seeded batch for each pass and for their full schedule."""
    if args.cuda is not None:
        from matter_physics.cuda import register_cuda

        register_cuda(args.cuda)
    partial = args.cuda and set(args.cuda_passes) != set(CUDA_PASSES)
    with native.reference() if partial else nullcontext():
        return _profile(args)


def _profile(args):
    chem = compile_catalog()
    grid = Config(*args.grid)
    seeds = range(FIRST_SEED, FIRST_SEED + args.worlds)
    worlds = [build_ecosystem_cells(grid, chem, seed) for seed in seeds]
    cells = jax.tree.map(lambda *fields: jnp.stack(fields), *worlds)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(FIRST_SEED, FIRST_SEED + args.worlds))
    inputs = jax.block_until_ready((cells, keys))
    use_sim = native.enabled(worlds[0], chem, keys[0])
    passes = DEFAULT_PASSES if use_sim else configured_passes(None, args.cuda_passes)
    movement = "cuda" if "move" in args.cuda_passes else "jax"
    if use_sim:
        movement = "cpp" if jax.default_backend() == "cpu" else "cuda"
    rates = pass_rates_for_ticks(args.physics_ticks)
    calls = 8 * rate_cycle_period(rates) * args.cycles
    timings = {}
    for index, (fn, rate) in enumerate(zip(passes, rates, strict=True)):
        run = _isolated_pass(fn, chem, index, rate, calls)
        default = DEFAULT_PASSES[index]
        compare = args.compare and (use_sim or fn is not default)
        reference = _isolated_pass(default, chem, index, rate, calls) if compare else None
        timings[default.__name__] = {"rate": rate, **_measure(run, inputs, calls, args.reps, reference)}

    def scheduled(implementations):
        return lambda state, key: run_ticks(state, chem, key, 0, calls, passes=implementations, rates=rates)

    baseline = scheduled(DEFAULT_PASSES) if args.compare else None
    tick = _measure(scheduled(passes), inputs, calls, args.reps, baseline)
    report = {
        "device": jax.devices()[0].device_kind,
        "backend": jax.default_backend(),
        "movement_backend": movement,
        "cuda_passes": args.cuda_passes,
        "jax_version": jax.__version__,
        "terrain": "ecosystem",
        "first_seed": FIRST_SEED,
        "worlds": args.worlds,
        "grid": args.grid,
        "physics_ticks_per_step": args.physics_ticks,
        "calls_per_sample": calls,
        "reps": args.reps,
        "unit": "ms per batched pass or scheduled tick",
        "isolated": timings,
        "scheduled_tick": tick,
    }
    if args.compare:
        report["compare"] = True
        report["parity"] = tick["parity"] and all(row.get("parity", True) for row in timings.values())
    return report


def main(argv=None):
    """Print the timings and optionally save a JSON copy."""
    args = parse_args(argv)
    report = profile(args)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if report.get("parity") is False:
        raise SystemExit("CUDA physics differed from JAX. See mismatched_fields in the report.")


if __name__ == "__main__":
    main()
