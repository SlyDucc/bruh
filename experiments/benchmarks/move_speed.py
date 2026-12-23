"""Compare full and sparse movement with timed scans and a separate per-tick replay."""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.physics.move import idle_move_blocks, move_pass, sparse_move_batch
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells


def _batch(args, chem):
    grid = Config(*args.grid)
    if args.scene == "demo":
        worlds = [build_demo_cells(grid, chem, 1000 + i)[0] for i in range(args.worlds)]
        return jax.tree.map(lambda *values: jnp.stack(values), *worlds)

    base = initial_cells(grid, chem)
    cells = jax.tree.map(lambda x: jnp.broadcast_to(x, (args.worlds, *x.shape)), base)
    if args.scene == "idle":
        return cells
    # Temperature differences drive gas movement without relying on a random sideways exchange.
    rng = np.random.default_rng(1000)
    interior = (args.worlds, *(size - 2 for size in args.grid))
    temp = rng.uniform(-50, 200, size=interior).astype(np.float32)
    return cells.replace(temp=cells.temp.at[:, 1:-1, 1:-1, 1:-1].set(jnp.asarray(temp, cells.temp.dtype)))


def _tick(cells, index, chem, capacity, skip_idle=False):
    keys = jax.random.split(jax.random.PRNGKey(index), cells.material.shape[0])
    if capacity is None:
        full = jax.vmap(move_pass, in_axes=(0, None, 0, None))
        return full(cells, chem, keys, index % 8), False
    return sparse_move_batch(cells, chem, keys, index % 8, capacity, skip_idle=skip_idle)


def _replay(cells, chem, capacity, ticks, skip_idle):
    """Keep both trajectories on device and copy only per-tick diagnostics to the host."""

    def compare(pair, index):
        reference, candidate = pair
        idle = jax.vmap(idle_move_blocks, in_axes=(0, None, None))(reference, chem, index % 8)
        active = jnp.sum(~idle)
        reference, _ = _tick(reference, index, chem, None)
        candidate, fallback = _tick(candidate, index, chem, capacity, skip_idle)
        equal = jax.tree.map(lambda x, y: jnp.array_equal(x.view(jnp.uint8), y.view(jnp.uint8)), reference, candidate)
        return (reference, candidate), (active, fallback, jnp.all(jnp.stack(jax.tree.leaves(equal))))

    _, diagnostics = jax.lax.scan(compare, (cells, cells), jnp.arange(ticks))
    counts, fallback, matches = jax.device_get(diagnostics)
    if not matches.all():
        raise AssertionError(f"movement differs at tick {np.flatnonzero(~matches)[0]}")
    np.testing.assert_array_equal(fallback, counts > capacity)
    return counts, fallback


def _compile(cells, chem, capacity, ticks, skip_idle):
    def tick(state, index):
        return _tick(state, index, chem, capacity, skip_idle)

    start = time.perf_counter()
    run = jax.jit(lambda state: jax.lax.scan(tick, state, jnp.arange(ticks))).lower(cells).compile()
    memory = run.memory_analysis()
    report = {
        "capacity": capacity,
        "compile_s": time.perf_counter() - start,
        "temporary_bytes": None if memory is None else memory.temp_size_in_bytes,
        "samples_us_per_tick": [],
    }
    return run, report


def _measure(cells, chem, args, capacity):
    runs, reports, final = {}, {}, {}
    variants = {"full": None, "sparse": capacity}
    if args.compare_idle:
        variants["early_exit"] = capacity
    for name, limit in variants.items():
        runs[name], reports[name] = _compile(cells, chem, limit, args.ticks, name == "early_exit")
        final[name], fallback = jax.block_until_ready(runs[name](cells))
        reports[name]["fallback_ticks"] = int(fallback.sum())
        if name != "full":
            for left, right in zip(jax.tree.leaves(final["full"]), jax.tree.leaves(final[name]), strict=True):
                np.testing.assert_array_equal(left, right)
    # Rotate and reverse so each variant runs in every position equally often.
    names = list(runs)
    for sample in range(8 if len(names) == 2 else 12):
        if len(names) > 2 and sample % 2 == 0:
            names = names[1:] + names[:1]
        for name in names if sample % 2 == 0 else reversed(names):
            start = time.perf_counter()
            jax.block_until_ready(runs[name](cells))
            elapsed = (time.perf_counter() - start) * 1e6 / args.ticks
            reports[name]["samples_us_per_tick"].append(elapsed)
    for report in reports.values():
        report["median_us_per_tick"] = statistics.median(report["samples_us_per_tick"])
    return reports


def _benchmark(cells, chem, args, capacity):
    reports = _measure(cells, chem, args, capacity)
    counts, fallback = _replay(cells, chem, capacity, args.ticks, args.compare_idle)
    if int(fallback.sum()) != reports["sparse"]["fallback_ticks"]:
        raise AssertionError("replay and warmup fallback counts differ")
    if args.compare_idle and reports["early_exit"]["fallback_ticks"] != int(fallback.sum()):
        raise AssertionError("early exit changed fallback count")
    utilization = counts / capacity
    activity = {
        "matched_ticks": args.ticks,
        "idle_ticks": int((counts == 0).sum()),
        "blocks": cells.material.size // 8,
        "mean_active_blocks": float(counts.mean()),
        "max_active_blocks": int(counts.max()),
        "mean_capacity_ratio": float(utilization.mean()),
        "p95_capacity_ratio": float(np.percentile(utilization, 95)),
        "max_capacity_ratio": float(utilization.max()),
    }
    return {**vars(args), "capacity": capacity, "device": jax.devices()[0].device_kind, **activity, **reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32])
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--capacity", type=int, nargs="+", required=True, help="maximum active blocks across the batch")
    parser.add_argument("--scene", choices=("demo", "dense", "idle"), default="demo")
    parser.add_argument("--compare-idle", action="store_true", help="also time the zero-active-block early exit")
    args = parser.parse_args()
    if min(args.worlds, args.ticks, *args.capacity) < 1:
        parser.error("worlds, ticks and capacity must be positive")
    chem = compile_catalog()
    cells = _batch(args, chem)
    reports = [_benchmark(cells, chem, args, capacity) for capacity in args.capacity]
    print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))


if __name__ == "__main__":
    main()
