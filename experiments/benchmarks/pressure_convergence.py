"""Measure closed-channel pressure error and warm solve cost for ADR 0020."""

import csv
import sys
import time
from statistics import median

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.fluids.pressure import project_velocity


def _column(model, length, mixed):
    """Start with no pressure to expose the cost of propagating a load over the full channel."""
    cells = initial_cells(Config(4, length + 2, 4, cell_size_m=float(model.cell_size_m)), model)
    material = cells.material.at[1:-1, 1:-1, 1:-1].set(model.names.index("rock"))
    material = material.at[1, 1:-1, 1].set(model.names.index("water"))
    if mixed:
        material = material.at[1, length // 2 + 1 : -1, 1].set(model.names.index("air"))
    cells = cells.replace(material=material, temp=jnp.full_like(cells.temp, 20))
    gravity = jnp.zeros((3, *material.shape)).at[1].set(-9.81 * model.tick_s)
    return cells, gravity, jnp.zeros(material.shape)


def _measure(solve, inputs, count, spacing):
    args = (*inputs, jnp.int32(count))
    jax.block_until_ready(solve(*args))
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        velocity, _ = jax.block_until_ready(solve(*args))
        samples.append(time.perf_counter() - start)
    faces = np.asarray(velocity)
    net = sum(np.roll(field, 1, axis) - field for axis, field in enumerate(faces))
    flux = np.max(np.abs(net)) * spacing**2
    speed = np.max(np.abs(faces))
    # Compare both errors to the column rest speed through one face.
    within = speed <= 1e-5 and flux <= 1e-5 * spacing**2
    return float(speed), float(flux), bool(within), median(samples) * 1000


def main():
    """Write per-solve CPU or accelerator results with compiler-estimated scratch memory."""
    writer = csv.writer(sys.stdout)
    writer.writerow(
        (
            "device",
            "length_m",
            "dx_m",
            "fluid",
            "iterations",
            "max_m_s",
            "max_net_m3_s",
            "within",
            "median_ms",
            "temp_bytes",
        )
    )
    for length_m in (4, 8):
        for spacing in (0.25, 0.125):
            model = compile_catalog(cell_size_m=spacing)
            length = int(length_m / spacing)

            def project(cells, velocity, pressure, count, chem=model):
                return project_velocity(cells, chem, velocity, pressure, count)

            water = _column(model, length, False)
            solve = jax.jit(project).lower(*water, jnp.int32(0)).compile()
            analysis = solve.memory_analysis()
            memory = None if analysis is None else analysis.temp_size_in_bytes
            for fluid, inputs in (("water", water), ("water-air", _column(model, length, True))):
                for count in (0, 16, 64, 256, 1024, 4096, 16384, 65536):
                    row = _measure(solve, inputs, count, spacing)
                    writer.writerow((jax.default_backend(), length_m, spacing, fluid, count, *row, memory))


if __name__ == "__main__":
    main()
