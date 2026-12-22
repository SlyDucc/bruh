"""Compare synchronized movement times with one stage omitted on the initial Gate 5 worlds."""

import csv
import random
import sys
from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.fluids import flow
from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells


def _unchanged(cells, *args, **kwargs):
    return cells


def _compile(name, chem, plain, cells, keys):
    """Keep each omission local to tracing so the next variant sees the original functions."""
    overrides = {
        "no powder": (flow, "move_pass", _unchanged),
        "no refresh": (flow, "refresh_flow", _unchanged),
        "no diffusion": (flow, "gas_diffusion_pass", _unchanged),
        "no counterflow": (flow, "_counterflow", lambda c, chem, reserved: (c, jnp.zeros_like(reserved))),
    }
    data = plain if name == "block" else cells

    def one(c, key, phase):
        if name == "block":
            return flow.move_pass(c, chem, key, phase)
        iterations = 0 if name == "zero iterations" else 16
        return flow.flow_pass(c, chem, key, phase, iterations=iterations, paths=name != "no paths")

    with patch.object(*overrides[name]) if name in overrides else nullcontext():
        run = jax.jit(jax.vmap(one, in_axes=(0, 0, None))).lower(data, keys, jnp.int32(0)).compile()
    return lambda phase: jax.block_until_ready(run(data, keys, phase))


def main():
    """Write millisecond percentiles and paired differences from the full face solver."""
    chem = compile_catalog()
    worlds = [build_demo_cells(Config(32, 16, 32), chem, 1000 + i)[0] for i in range(64)]
    plain = jax.tree.map(lambda *a: jnp.stack(a), *worlds)
    cells = jax.jit(jax.vmap(lambda c: flow.enable_flow(c, chem)))(plain)
    keys = jax.random.split(jax.random.key(0), 64)
    names = [
        "block",
        "full",
        "zero iterations",
        "no paths",
        "no powder",
        "no refresh",
        "no diffusion",
        "no counterflow",
    ]
    runs = {}
    for name in names:
        runs[name] = _compile(name, chem, plain, cells, keys)
        runs[name](jnp.int32(0))
    samples = {name: [] for name in names}
    rng = random.Random(42)
    phases = [jnp.int32(i) for i in range(8)]
    for i in range(48):
        for name in rng.sample(names, len(names)):
            start = perf_counter()
            runs[name](phases[i % 8])
            samples[name].append(1000 * (perf_counter() - start))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("variant", "p10_ms", "median_ms", "p90_ms", "median_paired_delta_ms"))
    for name, times in samples.items():
        delta = np.median(np.array(samples["full"]) - times)
        writer.writerow((name, *(f"{v:.8f}" for v in np.percentile(times, [10, 50, 90])), f"{delta:.8f}"))


if __name__ == "__main__":
    main()
