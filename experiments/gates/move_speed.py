"""Compare sparse and full movement on Gate 5 demo worlds without other passes."""

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.passes.move import move_pass, sparse_move_batch
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells


def _runner(chem, capacity, ticks):
    def tick(cells, index):
        keys = jax.random.split(jax.random.PRNGKey(index), cells.material.shape[0])
        if capacity is None:
            full = jax.vmap(move_pass, in_axes=(0, None, 0, None))
            return full(cells, chem, keys, index % 8), False
        return sparse_move_batch(cells, chem, keys, index % 8, capacity)

    return jax.jit(lambda cells: jax.lax.scan(tick, cells, jnp.arange(ticks)))


def _measure(cells, chem, capacity, ticks):
    start = time.perf_counter()
    run = _runner(chem, capacity, ticks).lower(cells).compile()
    compile_s = time.perf_counter() - start
    result, fallback = jax.block_until_ready(run(cells))
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        jax.block_until_ready(run(cells))
        samples.append((time.perf_counter() - start) * 1e6 / ticks)
    return result, {
        "capacity": capacity,
        "compile_s": compile_s,
        "temporary_bytes": run.memory_analysis().temp_size_in_bytes,
        "fallback_ticks": int(fallback.sum()),
        "median_us_per_tick": statistics.median(samples),
        "samples_us_per_tick": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", nargs=3, type=int, default=[32, 16, 32])
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--capacity", type=int, required=True, help="maximum active blocks across the batch")
    args = parser.parse_args()
    if min(args.worlds, args.ticks, args.capacity) < 1:
        parser.error("worlds, ticks and capacity must be positive")
    chem = compile_catalog()
    grid = Config(*args.grid)
    worlds = [build_demo_cells(grid, chem, 1000 + i)[0] for i in range(args.worlds)]
    cells = jax.tree.map(lambda *values: jnp.stack(values), *worlds)
    reference, full = _measure(cells, chem, None, args.ticks)
    candidate, sparse = _measure(cells, chem, args.capacity, args.ticks)
    for left, right in zip(jax.tree.leaves(reference), jax.tree.leaves(candidate), strict=True):
        np.testing.assert_array_equal(left, right)
    print(json.dumps(dict(device=jax.devices()[0].device_kind, **vars(args), full=full, sparse=sparse), indent=2))


if __name__ == "__main__":
    main()
