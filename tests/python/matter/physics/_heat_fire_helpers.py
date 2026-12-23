"""Shared builders for the heat and fire test modules."""

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry

SIZE = 6


def _id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells(
    chem: Chemistry,
    placements: dict[tuple[int, int, int], str] | None = None,
    temps: dict[tuple[int, int, int], float] | None = None,
    burns: dict[tuple[int, int, int], int] | None = None,
    ages: dict[tuple[int, int, int], int] | None = None,
    fill: str | None = None,
    size: int = SIZE,
) -> Cells:
    """Return initial cells with named materials, temperatures, and counters placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    if fill is not None:
        material[:] = _id(chem, fill)
    for coord, name in (placements or {}).items():
        material[coord] = _id(chem, name)
    temp = np.array(cells.temp, dtype=np.float32)
    for coord, value in (temps or {}).items():
        temp[coord] = value
    burn = np.zeros((size, size, size), dtype=np.uint8)
    for coord, value in (burns or {}).items():
        burn[coord] = value
    cells = cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    cells = cells.replace(burn=jnp.asarray(burn, dtype=jnp.uint8))
    if ages:
        age = np.zeros((size, size, size), dtype=np.uint8)
        for coord, value in ages.items():
            age[coord] = value
        cells = cells.replace(age=jnp.asarray(age, dtype=jnp.uint8))
    return cells


def _expected_diffusion(cells: Cells, chem: Chemistry, temp: jax.Array | None = None) -> jax.Array:
    """Recompute the heat formula from the chemistry arrays; return float32 temperatures before storage."""
    temp = cells.temp.astype(jnp.float32) if temp is None else temp
    cap = chem.density[cells.material].astype(jnp.float32) * chem.heat_capacity[cells.material].astype(jnp.float32)
    conductivity = chem.diffusivity[cells.material].astype(jnp.float32) * cap
    factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m**2)
    padded_temp = jnp.pad(temp, 1, mode="edge")
    padded_conductivity = jnp.pad(conductivity, 1, mode="edge")
    padded_cap = jnp.pad(cap, 1, mode="edge")
    slices = (
        (slice(2, None), slice(1, -1), slice(1, -1)),
        (slice(None, -2), slice(1, -1), slice(1, -1)),
        (slice(1, -1), slice(2, None), slice(1, -1)),
        (slice(1, -1), slice(None, -2), slice(1, -1)),
        (slice(1, -1), slice(1, -1), slice(2, None)),
        (slice(1, -1), slice(1, -1), slice(None, -2)),
    )
    delta = jnp.zeros_like(temp)
    for neighbor in slices:
        neighbor_conductivity = padded_conductivity[neighbor]
        neighbor_cap = padded_cap[neighbor]
        k_sum = conductivity + neighbor_conductivity
        k_pair = jnp.where(
            k_sum > 0.0,
            2.0 * conductivity * neighbor_conductivity / jnp.where(k_sum > 0.0, k_sum, 1.0),
            0.0,
        )
        g_eff = jnp.minimum(k_pair * factor, 0.125 * jnp.minimum(cap, neighbor_cap))
        share = jnp.where(cap > 0.0, g_eff / jnp.where(cap > 0.0, cap, 1.0), 0.0)
        delta = delta + share * (padded_temp[neighbor] - temp)
    new_temp = temp + delta
    new_temp = new_temp.at[:, 0, :].set(chem.geo_temp)
    new_temp = new_temp.at[:, -1, :].set(chem.sky_temp)
    return new_temp


def _interior_energy(cells: Cells, chem: Chemistry) -> float:
    """Return `sum(cap * temp)` over the rows away from the boundary rows."""
    cap = chem.density[cells.material] * chem.heat_capacity[cells.material]
    energy = (cap.astype(jnp.float32) * cells.temp.astype(jnp.float32))[:, 1:-1, :]
    return float(jnp.sum(energy))


def _pool_cells(chem: Chemistry, size: int, water_temp: float) -> Cells:
    """Return a 4 by 4 warm water pool at y=2 with warm air above it on an air grid."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    temp = np.array(cells.temp, dtype=np.float32)
    lo = size // 4
    for x in range(lo, lo + 4):
        for z in range(lo, lo + 4):
            material[x, 2, z] = _id(chem, "water")
            temp[x, 2, z] = water_temp
            temp[x, 3, z] = water_temp - 4.0
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
    )
