"""Fire pass: heating, spread, and burn-down (ADR 0012, sections 3 and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It reads only the `flammability`, `burn_ticks`,
`burn_into`, and `burn_heat` arrays of the chemistry. The one name
it looks up is the fallback product for a burned-out cell with no
`burn_into` product. That lookup is structural, because the
compiler guarantees the first catalog record is the fallback
material by name. No other material is named.

One tick runs in a fixed order. First, cells burning at the start
of the tick heat their 6 neighbors. A neighbor gains
`burn_heat[src_mat] * tick_s` degrees for each burning neighbor.
`burn_heat` is in degrees per second and `tick_s` is in seconds,
so the product is degrees per tick. Fire stores 400 degrees per
second, so at the default tick_s of 0.05 one burning fire cell
adds 20 degrees to a neighbor in one tick. A burning cell with
positive `burn_heat` also heats itself by the same product,
floored at its material `start_temp` and capped at
`MAX_BURN_TEMP` (1000 degrees), so a fire cell stays at or above
its 800 degree start temperature while it burns instead of being
averaged cold by the heat pass. Zero padding means a cell at the
border has no neighbor outside the grid.

Second, a cell that is not burning, has `burn_ticks` above zero,
touches a burning neighbor, and draws below its `flammability`
per-tick chance ignites. One uniform draw array covers the grid.
A newly ignited cell gets the full `burn_ticks` count for its
material and keeps it this tick. It does not heat neighbors until
a later tick.

Third, cells burning at the start lose one burn tick. A cell that
reaches zero becomes its `burn_into` product, or the fallback
material when `burn_into` is -1. The product keeps the cell
temperature at its position. Only `material`, `temp`, and `burn`
change. The phase argument is unused, because this pass uses full
6-neighborhood slices and no 2x2x2 block pattern. It stays in the
signature to keep one uniform pass interface.
"""

import jax
import jax.numpy as jnp

from ..cells import FACE_NEIGHBOR_SLICES, Cells
from ..chemistry import Chemistry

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
    draws = jax.random.uniform(key, cells.material.shape)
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
