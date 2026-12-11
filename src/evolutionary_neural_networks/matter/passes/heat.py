"""Heat pass: conduction, boundary temperatures, and phase changes (ADR 0012, sections 2, 3, and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
`diffusivity`, `temp_high`, `high_into`, `temp_low`, and `low_into`
arrays of the chemistry, plus the `tick_s`, `cell_size_m`,
`heat_speedup`, `geo_temp`, and `sky_temp` scalars.

Diffusion is explicit and static. Work happens in float32 from the
bfloat16 temperature field. Each cell takes a share of the
temperature gap to each of its 6 neighbors. The share for one
neighbor is the pair coefficient

`clamp(0.5 * (diffusivity_i + diffusivity_j) * heat_speedup *
tick_s / cell_size_m^2, 0, 1/6)`.

`diffusivity` is in m^2/s, `tick_s` is in seconds, and
`cell_size_m` is in meters, so the product before the clamp is
dimensionless. The `heat_speedup` scalar is a dimensionless game
speed (default 400000). Water has diffusivity about 1.4e-7 m^2/s,
so at tick_s 0.05 and cell size 0.25 m the share is about 0.046.
The clamp caps each pair share at 1/6, so the total share over
6 neighbors stays below 1 and the explicit step stays stable
even for materials with a large diffusivity, such as air.
Neighbors come from shifted slices of edge-padded arrays. Edge
padding copies the cell value at the border, so the temperature
gap to a padded neighbor is zero and no heat crosses the side
faces.

After diffusion, the bottom row `y = 0` is set to `geo_temp` and
the top row `y = Y - 1` is set to `sky_temp`. The bottom row is
the geothermal source (default 30 degrees). The top row is the
sky (default 20 degrees). Interior cells next to these rows
diffuse from them on the next tick. The side faces keep the
no-flux rule from edge padding. These boundary temperatures are
compile parameters, not material properties, so this pass names
no material for them.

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

# Shifted slice pairs for the 6 neighbors of a `[x, y, z]` grid in an
# edge-padded array. Each pair reads the same neighbor cell from the
# padded temperature array and from the padded diffusivity array.
_NEIGHBOR_SLICES = (
    (slice(2, None), slice(1, -1), slice(1, -1)),
    (slice(None, -2), slice(1, -1), slice(1, -1)),
    (slice(1, -1), slice(2, None), slice(1, -1)),
    (slice(1, -1), slice(None, -2), slice(1, -1)),
    (slice(1, -1), slice(1, -1), slice(2, None)),
    (slice(1, -1), slice(1, -1), slice(None, -2)),
)

# Per-pair stability cap. Six neighbors at the cap give a total
# share of 1, so no cell gives away more heat than it holds.
_MAX_PAIR_SHARE = 1.0 / 6.0


def heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with heat diffused and phase changes applied.

    The key and the phase are unused. Diffusion needs no randomness
    and no 2x2x2 block pattern, so both stay in the signature only
    to keep one uniform pass interface. The result is deterministic
    for a fixed input.
    """
    del key, phase
    temp = cells.temp.astype(jnp.float32)
    diffusivity = chem.diffusivity[cells.material].astype(jnp.float32)
    # Dimensionless factor from the compile scalars. The scalars stay
    # as arrays here, so the pass also works under `jax.jit`.
    factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m**2)
    padded_temp = jnp.pad(temp, 1, mode="edge")
    padded_diffusivity = jnp.pad(diffusivity, 1, mode="edge")
    delta = jnp.zeros_like(temp)
    for neighbor in _NEIGHBOR_SLICES:
        neighbor_temp = padded_temp[neighbor]
        neighbor_diffusivity = padded_diffusivity[neighbor]
        share = jnp.clip(0.5 * (diffusivity + neighbor_diffusivity) * factor, 0.0, _MAX_PAIR_SHARE)
        delta = delta + share * (neighbor_temp - temp)
    new_temp = temp + delta
    new_temp = new_temp.at[:, 0, :].set(chem.geo_temp)
    new_temp = new_temp.at[:, -1, :].set(chem.sky_temp)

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
