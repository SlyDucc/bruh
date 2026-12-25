"""Heat pass: conduction, boundary temperatures, and phase changes (ADR 0012, sections 2, 3, and 5).

The rules are in `docs/explanation/material-world-physics.md` ("Heat and fire"). This module also fixes these details:

- Conduction runs in float32. Per cell, `cap = density * heat_capacity` and `k = diffusivity * cap`, so a probe that
  sets `diffusivity` to zero stops conduction. For each of the 6 neighbors, the pair conductivity is the harmonic
  mean `2 * k_i * k_j / (k_i + k_j)`, `g_raw = k_pair * heat_speedup * tick_s / cell_size_m^2`, and
  `g_eff = min(g_raw, 1/8 * min(cap_i, cap_j))`. A cell gains `g_eff / cap_i` of the temperature gap to that
  neighbor, so `sum(cap * temp)` is conserved away from the boundary rows.
- The 1/8 cap keeps at least 25% of a cell heat over 6 neighbors. Without it, air averaged a fire cell to its
  neighbors in one tick, in a checkerboard pattern.
- Neighbors come from edge-padded arrays. The gap to a padded neighbor is zero, so no heat crosses the side faces.
- After diffusion, row `y = 0` is set to `geo_temp` and row `y = Y - 1` to `sky_temp`. Both are compile
  parameters, so this pass names no material for them.
- Phase changes read the temperature after the boundary rows are set. The thresholds are strict and the high check
  runs first, so ice and water at 0 degrees stay as they are. A changed cell resets `burn` and `age` to zero.
- The result is stored as bfloat16 with stochastic rounding. The spacing of bfloat16 is 0.5 degrees at 90 degrees, but
  water in air loses about 0.02 degrees per tick, so nearest rounding would keep it hot forever
  (`test_hot_solids_and_liquids_cool_in_air`).
"""

import jax
import jax.numpy as jnp

from ..cells import FACE_NEIGHBOR_SLICES, Cells
from ..chemistry import Chemistry

# Per-pair stability cap on the symmetric conductance. Six
# neighbors at the cap move at most 3/4 of a cell heat, so every
# cell keeps at least 25% of its temperature gap.
_MAX_PAIR_SHARE = 0.125


def _store_temp(temp: jax.Array, key: jax.Array) -> jax.Array:
    """Round float32 to bfloat16 up or down at random, so that the mean stays exact.

    A bfloat16 is the top half of a float32, so a uniform 16-bit draw carries into it with the chance of the
    dropped fraction. A value that bfloat16 holds exactly never changes. One key draw starts a multiply-xorshift
    hash of the cell index, because a full `jax.random` draw per cell costs several times as much.
    """
    index = jnp.arange(temp.size, dtype=jnp.uint32).reshape(temp.shape)
    mixed = (index + jax.random.bits(key, (), jnp.uint32)) * jnp.uint32(0x9E3779B1)
    draws = ((mixed ^ (mixed >> 15)) * jnp.uint32(0x85EBCA6B)) >> 16
    bits = jax.lax.bitcast_convert_type(temp, jnp.uint32) + draws
    return jax.lax.bitcast_convert_type((bits >> 16).astype(jnp.uint16), jnp.bfloat16)


def _heat_properties(chem: Chemistry, material):
    cap = chem.density[material].astype(jnp.float32) * chem.heat_capacity[material].astype(jnp.float32)
    conductivity = chem.diffusivity[material].astype(jnp.float32) * cap
    factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m**2)
    return cap, conductivity, factor


def _pair_share(cap, conductivity, neighbor_cap, neighbor_conductivity, factor):
    k_sum = conductivity + neighbor_conductivity
    k_pair = jnp.where(
        k_sum > 0.0, 2.0 * conductivity * neighbor_conductivity / jnp.where(k_sum > 0.0, k_sum, 1.0), 0.0
    )
    g_raw = k_pair * factor
    g_eff = jnp.minimum(g_raw, _MAX_PAIR_SHARE * jnp.minimum(cap, neighbor_cap))
    return jnp.where(cap > 0.0, g_eff / jnp.where(cap > 0.0, cap, 1.0), 0.0)


def heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Return new cells with heat diffused and phase changes applied.

    The key only draws the rounding of the stored temperature. The phase
    is unused, because diffusion needs no 2x2x2 block pattern.
    """
    del phase
    temp = cells.temp.astype(jnp.float32)
    cap, conductivity, factor = _heat_properties(chem, cells.material)
    padded_temp = jnp.pad(temp, 1, mode="edge")
    padded_conductivity = jnp.pad(conductivity, 1, mode="edge")
    padded_cap = jnp.pad(cap, 1, mode="edge")
    delta = jnp.zeros_like(temp)
    for neighbor in FACE_NEIGHBOR_SLICES:
        neighbor_temp = padded_temp[neighbor]
        neighbor_conductivity = padded_conductivity[neighbor]
        neighbor_cap = padded_cap[neighbor]
        share = _pair_share(cap, conductivity, neighbor_cap, neighbor_conductivity, factor)
        delta = delta + share * (neighbor_temp - temp)
    return _finish_heat(cells, chem, key, temp + delta)


def cuda_heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Look up per-material heat shares in CUDA and apply the reference phase and rounding rules."""
    del phase
    cap, conductivity, factor = _heat_properties(chem, slice(None))
    # Keep division on the GPU like the grid-dependent reference. Host constant folding changes the
    # last bit of some shares and can flip stochastic rounding (test_heat_batched_replay).
    cap, conductivity = jax.lax.optimization_barrier((cap, conductivity))
    shares = _pair_share(cap[:, None], conductivity[:, None], cap[None, :], conductivity[None, :], factor)
    diffuse = jax.ffi.ffi_call(
        "enn_heat", jax.ShapeDtypeStruct(cells.temp.shape, jnp.float32), vmap_method="broadcast_all"
    )
    return _finish_heat(cells, chem, key, diffuse(cells.material, cells.temp, shares))


def _finish_heat(cells: Cells, chem: Chemistry, key: jax.Array, new_temp: jax.Array) -> Cells:
    """Compare phase thresholds before stochastic rounding, including at the two fixed boundaries."""
    new_temp = new_temp.at[:, 0, :].set(chem.geo_temp)
    new_temp = new_temp.at[:, -1, :].set(chem.sky_temp)

    material = cells.material
    do_high = (new_temp > chem.temp_high[material]) & (chem.high_into[material] >= 0)
    do_low = ~do_high & (new_temp < chem.temp_low[material]) & (chem.low_into[material] >= 0)
    changed = do_high | do_low
    new_material = jnp.where(do_high, chem.high_into[material], jnp.where(do_low, chem.low_into[material], material))
    new_mat = new_material.astype(cells.material.dtype)
    return cells.replace(
        material=new_mat,
        temp=_store_temp(new_temp, key),
        burn=jnp.where(changed, 0, cells.burn).astype(cells.burn.dtype),
        age=jnp.where(changed, 0, cells.age).astype(cells.age.dtype),
        moisture=None if cells.moisture is None else jnp.where(changed, jnp.uint8(0), cells.moisture),
    )
