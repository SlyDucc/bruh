"""Heat pass: conduction, boundary temperatures, and phase changes (ADR 0012, sections 2, 3, and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
`density`, `heat_capacity`, `diffusivity`, `temp_high`, `high_into`,
`temp_low`, and `low_into` arrays of the chemistry, plus the
`tick_s`, `cell_size_m`, `heat_speedup`, `geo_temp`, and `sky_temp`
scalars.

Conduction is energy-conserving and explicit. Work happens in
float32 from the bfloat16 temperature field. Each cell has a
volumetric heat capacity `cap = density * heat_capacity` and an
effective conductivity `k = diffusivity * cap`. That product
equals the catalog conductivity for materials with positive
density and heat capacity, and it stays zero when a probe sets
`diffusivity` to zero. For each of the 6 neighbors, the pair
conductivity is the harmonic mean `2 * k_i * k_j / (k_i + k_j)`,
the dimensionless conductance is `g_raw = k_pair * heat_speedup *
tick_s / cell_size_m^2`, and the symmetric cap is
`g_eff = min(g_raw, 1/8 * min(cap_i, cap_j))`. A cell gains
`share = g_eff / cap_i` of the temperature gap to that neighbor.
The transferred energy `g_eff * (T_j - T_i)` is equal and opposite
for both cells, so total `sum(cap * temp)` is conserved away from
the boundary rows. The 1/8 cap keeps at least 25% of a cell heat
over 6 neighbors and removes the old checkerboard wipeout, where
air averaged a fire cell to its neighbors in one tick. Neighbors
come from shifted slices of edge-padded arrays. Edge padding
copies the cell value at the border, so the temperature gap to a
padded neighbor is zero and no heat crosses the side faces.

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
# padded temperature, conductivity, and heat-capacity arrays.
_NEIGHBOR_SLICES = (
    (slice(2, None), slice(1, -1), slice(1, -1)),
    (slice(None, -2), slice(1, -1), slice(1, -1)),
    (slice(1, -1), slice(2, None), slice(1, -1)),
    (slice(1, -1), slice(None, -2), slice(1, -1)),
    (slice(1, -1), slice(1, -1), slice(2, None)),
    (slice(1, -1), slice(1, -1), slice(None, -2)),
)

# Per-pair stability cap on the symmetric conductance. Six
# neighbors at the cap move at most 3/4 of a cell heat, so every
# cell keeps at least 25% of its temperature gap.
_MAX_PAIR_SHARE = 0.125


def heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with heat diffused and phase changes applied.

    The key and the phase are unused. Diffusion needs no randomness
    and no 2x2x2 block pattern, so both stay in the signature only
    to keep one uniform pass interface. The result is deterministic
    for a fixed input.
    """
    del key, phase
    temp = cells.temp.astype(jnp.float32)
    cap = chem.density[cells.material].astype(jnp.float32) * chem.heat_capacity[cells.material].astype(jnp.float32)
    conductivity = chem.diffusivity[cells.material].astype(jnp.float32) * cap
    # Dimensionless factor from the compile scalars. The scalars stay
    # as arrays here, so the pass also works under `jax.jit`.
    factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m**2)
    padded_temp = jnp.pad(temp, 1, mode="edge")
    padded_conductivity = jnp.pad(conductivity, 1, mode="edge")
    padded_cap = jnp.pad(cap, 1, mode="edge")
    delta = jnp.zeros_like(temp)
    for neighbor in _NEIGHBOR_SLICES:
        neighbor_temp = padded_temp[neighbor]
        neighbor_conductivity = padded_conductivity[neighbor]
        neighbor_cap = padded_cap[neighbor]
        k_sum = conductivity + neighbor_conductivity
        k_pair = jnp.where(
            k_sum > 0.0, 2.0 * conductivity * neighbor_conductivity / jnp.where(k_sum > 0.0, k_sum, 1.0), 0.0
        )
        g_raw = k_pair * factor
        g_eff = jnp.minimum(g_raw, _MAX_PAIR_SHARE * jnp.minimum(cap, neighbor_cap))
        share = jnp.where(cap > 0.0, g_eff / jnp.where(cap > 0.0, cap, 1.0), 0.0)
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
