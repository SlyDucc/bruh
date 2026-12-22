"""Fire pass: heating, spread, and burn-down (ADR 0012, sections 3 and 5).

The rules are in `docs/explanation/material-world-physics.md` ("Heat and fire"). This module also fixes these details:

- The one material this pass looks up is the fallback product for a burned-out cell with no `burn_into`. The
  compiler guarantees that the first catalog record is that material.
- A burning cell with positive `burn_heat` heats itself by `burn_heat * tick_s`, floored at its material
  `start_temp` and capped at `MAX_BURN_TEMP`, so the heat pass does not average a fire cell cold while it burns.
- Heating uses zero padding, so a cell at the border has no neighbor outside the grid.
- Ignition needs `burn_ticks` above zero, a burning neighbor, and a draw below the `flammability` chance. One
  uniform draw array covers the grid. A newly ignited cell gets the full `burn_ticks` of its material, keeps it this
  tick, and does not heat neighbors until a later tick.
- A burned-out cell keeps its temperature. Only `material`, `temp`, and `burn` change.
- The phase argument is unused, because this pass uses full 6-neighborhood slices and no block pattern. It stays in
  the signature to keep one uniform pass interface.
"""

import jax
import jax.numpy as jnp

from ..cells import FACE_NEIGHBOR_SLICES, Cells
from ..chemistry import Chemistry
from ..draws import uniform

MAX_BURN_TEMP = 1000.0
AUTO_IGNITE_TEMP = 300.0


def _neighbor_sum(values: jax.Array) -> jax.Array:
    """Return the sum over the 6 neighbors of a grid array; a neighbor outside the grid reads as zero."""
    padded = jnp.pad(values, 1, mode="constant")
    total = jnp.zeros_like(values)
    for neighbor in FACE_NEIGHBOR_SLICES:
        total = total + padded[neighbor]
    return total


def fire_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells after one tick of heating, spread, and burn-down."""
    del phase
    material = cells.material
    burning_start = cells.burn > 0
    heat_out = jnp.where(burning_start, chem.burn_heat[material].astype(jnp.float32) * chem.tick_s, 0.0)
    temp_with_nbrs = cells.temp.astype(jnp.float32) + _neighbor_sum(heat_out)
    self_active = burning_start & (chem.burn_heat[material] > 0.0)
    self_cap = jnp.maximum(chem.start_temp[material].astype(jnp.float32), jnp.float32(MAX_BURN_TEMP))
    self_heated = jnp.minimum(
        jnp.maximum(temp_with_nbrs + heat_out, chem.start_temp[material].astype(jnp.float32)),
        self_cap,
    )
    heated_temp = jnp.where(self_active, self_heated, temp_with_nbrs)

    burning_neighbor = _neighbor_sum(burning_start.astype(jnp.float32)) > 0
    draws = uniform(key, cells.material.shape)
    hot_enough = cells.temp.astype(jnp.float32) >= jnp.float32(AUTO_IGNITE_TEMP)
    moist_f = (
        jnp.zeros_like(heated_temp)
        if cells.moisture is None
        else cells.moisture.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    )
    eff_flam = chem.flammability[material] * jnp.maximum(0.0, 1.0 - 2.0 * moist_f)
    ignite = ~burning_start & (chem.burn_ticks[material] > 0) & (burning_neighbor | hot_enough) & (draws < eff_flam)

    burn32 = cells.burn.astype(jnp.int32)
    decremented = jnp.where(burning_start, burn32 - 1, burn32)
    new_burn = jnp.where(ignite, chem.burn_ticks[material], decremented)
    burned_out = burning_start & (new_burn == 0)
    fallback = chem.names.index("air")
    burn_product = jnp.where(chem.burn_into[material] >= 0, chem.burn_into[material], fallback)
    new_material = jnp.where(burned_out, burn_product, material).astype(cells.material.dtype)
    new_moisture = cells.moisture
    if new_moisture is not None:
        dry_step = jnp.where(burning_neighbor | hot_enough | (new_burn > 0), jnp.int32(24), jnp.int32(0))
        dried = jnp.maximum(new_moisture.astype(jnp.int32) - dry_step, 0).astype(jnp.uint8)
        new_moisture = jnp.where(burned_out, jnp.uint8(0), dried)
    return cells.replace(
        material=new_material,
        temp=heated_temp.astype(cells.temp.dtype),
        burn=new_burn.astype(cells.burn.dtype),
        moisture=new_moisture,
    )
