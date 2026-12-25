"""Profile individual physics passes and complete scheduled ticks on Gate 5 terrain.

Each sample runs a compiled loop over all worlds from the same starting cells.
A pass runs alone on its own evolving output. Its time includes the loop and
its key schedule. Do not add pass times or treat them as shares of a tick.
The scheduled measurement uses run_ticks with Stage 1 rates and no agents.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.step import (
    DEFAULT_PASSES,
    movement_passes,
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
    parser.add_argument("--cuda-move", type=Path, metavar="PATH", help="use the CUDA movement library at PATH")
    parser.add_argument("--out", type=Path, help="also save the JSON report at this path")
    args = parser.parse_args(argv)
    if min(args.worlds, args.physics_ticks, args.cycles, args.reps) < 1:
        parser.error("--worlds, --physics-ticks, --cycles and --reps must be positive")
    if any(size < 4 or size % 2 for size in args.grid):
        parser.error("grid dimensions must be even and at least 4")
    return args


def _measure(fn, inputs, calls, reps):
    """Time a batch of worlds and report the cost per loop iteration."""
    start = time.perf_counter()
    run = jax.jit(jax.vmap(fn)).lower(*inputs).compile()
    compile_s = time.perf_counter() - start
    jax.block_until_ready(run(*inputs))
    samples_ms = []
    for _ in range(reps):
        start = time.perf_counter()
        jax.block_until_ready(run(*inputs))
        samples_ms.append(1000 * (time.perf_counter() - start) / calls)
    stats = run.memory_analysis()
    return {
        "compile_s": compile_s,
        "compiler_temp_bytes": stats.temp_size_in_bytes if stats is not None else None,
        "median_ms": statistics.median(samples_ms),
        "samples_ms": samples_ms,
    }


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
    if args.cuda_move is not None:
        from evolutionary_neural_networks.matter.physics.move.cuda import register_cuda

        register_cuda(args.cuda_move)
    passes = movement_passes(None, cuda_move=args.cuda_move is not None)
    chem = compile_catalog()
    grid = Config(*args.grid)
    seeds = range(FIRST_SEED, FIRST_SEED + args.worlds)
    worlds = [build_ecosystem_cells(grid, chem, seed) for seed in seeds]
    cells = jax.tree.map(lambda *fields: jnp.stack(fields), *worlds)
    keys = jax.vmap(jax.random.PRNGKey)(jnp.arange(FIRST_SEED, FIRST_SEED + args.worlds))
    inputs = jax.block_until_ready((cells, keys))
    rates = pass_rates_for_ticks(args.physics_ticks)
    calls = 8 * rate_cycle_period(rates) * args.cycles
    timings = {}
    for index, (fn, rate) in enumerate(zip(passes, rates, strict=True)):
        run = _isolated_pass(fn, chem, index, rate, calls)
        timings[DEFAULT_PASSES[index].__name__] = {"rate": rate, **_measure(run, inputs, calls, args.reps)}

    def scheduled(state, key):
        return run_ticks(state, chem, key, 0, calls, passes=passes, rates=rates)

    return {
        "device": jax.devices()[0].device_kind,
        "backend": jax.default_backend(),
        "movement_backend": "cuda" if args.cuda_move is not None else "jax",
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
        "scheduled_tick": _measure(scheduled, inputs, calls, args.reps),
    }


def main(argv=None):
    """Print the timings and optionally save a JSON copy."""
    args = parse_args(argv)
    text = json.dumps(profile(args), indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
