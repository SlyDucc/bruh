"""Heat pass: conduction, boundary temperatures, and phase changes (ADR 0012, sections 2, 3, and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
`conductivity`, `temp_high`, `high_into`, `temp_low`, and `low_into`
arrays of the chemistry.

Diffusion is explicit and static. Work happens in float32 from the
bfloat16 temperature field. Each cell takes a share of the
temperature gap to each of its 6 neighbors. The share for one
neighbor is `DIFFUSION_RATE` times a weight. The weight is half the
sum of the two conductivities, clamped to [0, 1]. The rate is 0.15,
so the total share over 6 neighbors is at most 6 * 0.15 * 1 = 0.9,
which is below 1 and keeps the explicit step stable. Neighbors come
from shifted slices of edge-padded arrays. Edge padding copies the
cell value at the border, so the temperature gap to a padded
neighbor is zero and no heat crosses the side faces.

After diffusion, the bottom row `y = 0` is set to `GEO_TEMP` and the
top row `y = Y - 1` is set to `SKY_TEMP`. The bottom row is the
geothermal source. The top row is the sky. Interior cells next to
these rows diffuse from them on the next tick. The side faces keep
the no-flux rule from edge padding. These boundary temperatures are
pass parameters, not material properties, so this pass names no
material for them.

Phase changes read the temperature after diffusion and after the
boundary rows are set. The thresholds are strict. A cell above
`temp_high` with a `high_into` product becomes that product. The
high check runs first. A cell not changed by the high check that is
below `temp_low` with a `low_into` product becomes that product. A
cell exactly at a threshold does not change, so ice and water at
0 degrees stay as they are. A changed cell resets `burn` and `age`
to zero. The new temperature is stored as bfloat16.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry

DIFFUSION_RATE = 0.15
GEO_TEMP = 1200.0
SKY_TEMP = 20.0

# Shifted slice pairs for the 6 neighbors of a `[x, y, z]` grid in an
# edge-padded array. Each pair reads the same neighbor cell from the
# padded temperature array and from the padded conductivity array.
_NEIGHBOR_SLICES = (
    (slice(2, None), slice(1, -1), slice(1, -1)),
    (slice(None, -2), slice(1, -1), slice(1, -1)),
    (slice(1, -1), slice(2, None), slice(1, -1)),
    (slice(1, -1), slice(None, -2), slice(1, -1)),
    (slice(1, -1), slice(1, -1), slice(2, None)),
    (slice(1, -1), slice(1, -1), slice(None, -2)),
)


def heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with heat diffused and phase changes applied.

    The key and the phase are unused. Diffusion needs no randomness
    and no 2x2x2 block pattern, so both stay in the signature only
    to keep one uniform pass interface. The result is deterministic
    for a fixed input.
    """
    del key, phase
    temp = cells.temp.astype(jnp.float32)
    conductivity = chem.conductivity[cells.material].astype(jnp.float32)
    padded_temp = jnp.pad(temp, 1, mode="edge")
    padded_conductivity = jnp.pad(conductivity, 1, mode="edge")
    delta = jnp.zeros_like(temp)
    for neighbor in _NEIGHBOR_SLICES:
        neighbor_temp = padded_temp[neighbor]
        neighbor_conductivity = padded_conductivity[neighbor]
        weight = jnp.clip(0.5 * (conductivity + neighbor_conductivity), 0.0, 1.0)
        delta = delta + DIFFUSION_RATE * weight * (neighbor_temp - temp)
    new_temp = temp + delta
    new_temp = new_temp.at[:, 0, :].set(GEO_TEMP)
    new_temp = new_temp.at[:, -1, :].set(SKY_TEMP)

    material = cells.material
    do_high = (new_temp > chem.temp_high[material]) & (chem.high_into[material] >= 0)
    do_low = ~do_high & (new_temp < chem.temp_low[material]) & (chem.low_into[material] >= 0)
    changed = do_high | do_low
    new_material = jnp.where(do_high, chem.high_into[material], jnp.where(do_low, chem.low_into[material], material))
    return cells.replace(
        material=new_material.astype(cells.material.dtype),
        temp=new_temp.astype(cells.temp.dtype),
        burn=jnp.where(changed, 0, cells.burn).astype(cells.burn.dtype),
        age=jnp.where(changed, 0, cells.age).astype(cells.age.dtype),
    )
