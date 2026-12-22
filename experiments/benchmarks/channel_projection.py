"""Measure the first pressure projection in a long, partially filled channel with an air return."""

from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.fluids.flow import _interface_head, _predict, enable_flow
from evolutionary_neural_networks.matter.fluids.parcels import fluid_density
from evolutionary_neural_networks.matter.fluids.pressure import _incoming, project_velocity


def channel(chem):
    """Keep the horizontal run at 7.5 m and the supply at 3 m at both resolutions."""
    scale = int(round(0.25 / float(chem.cell_size_m)))
    end, top, fill = 30 * scale, 14 * scale, 12 * scale
    cells = initial_cells(Config(end + 2, top + 2, 32, cell_size_m=float(chem.cell_size_m)), chem)
    water, air, rock = (chem.names.index(name) for name in ("water", "air", "rock"))
    material = cells.material.at[1:-1, 1:-1, 1:-1].set(rock)
    material = material.at[1:-1, 1, 16].set(air).at[1 : end // 2 + 1, 1, 16].set(water)
    material = material.at[1, 1 : fill + 1, 16].set(water).at[1, fill + 1 : top, 16].set(air)
    material = material.at[end, 2:top, 16].set(air).at[1:-1, top, 16].set(air)
    temp = chem.start_temp[material].astype(cells.temp.dtype)
    return enable_flow(cells.replace(material=material, temp=temp), chem)


def measure(chem):
    @jax.jit
    def solve(cells, predicted, interface, count):
        return project_velocity(cells, chem, predicted, cells.pressure_pa, count, interface_pa=interface)

    cells = channel(chem)
    rho = fluid_density(cells, chem)
    predicted = _predict(cells, chem, rho)
    interface = _interface_head(cells, chem, rho)
    print(f"water and air (kg/m³) {float(rho[1, 1, 16]):g} {float(rho[-2, 1, 16]):g}")
    for count in (0, 8, 16, 32, 64, 128, 512):
        args = cells, predicted, interface, jnp.int32(count)
        velocity, _ = jax.block_until_ready(solve(*args))
        times = []
        for _ in range(21):
            start = perf_counter()
            jax.block_until_ready(solve(*args))
            times.append(perf_counter() - start)
        imbalance = jnp.sum(_incoming(velocity) - velocity, axis=0) * chem.cell_size_m**2
        peak = float(jnp.max(jnp.abs(imbalance)))
        volume = peak * float(chem.tick_s)
        print(f"{float(chem.cell_size_m):.3f} {count:3d} {peak:.6g} {volume:.6g} {median(times) * 1e3:.3f}")


if __name__ == "__main__":
    print(jax.devices()[0], "spacing_m iterations max_m³/s max_m³/tick median_ms")
    for spacing in (0.125, 0.25):
        measure(compile_catalog(cell_size_m=spacing))
