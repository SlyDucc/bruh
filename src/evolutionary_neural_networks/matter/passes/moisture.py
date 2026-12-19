"""Moisture pass: porous absorption, capillary diffusion, and surface drying (ADR 0029, layer 3).

This module is layer 3. It imports layers 1 and 2 only, and never another pass.
It never names a material. Every rule reads only compiled chemistry tables
(`water_capacity`, `water_wicking`, `water_source`, `evap_rate`, and `empty`)
and the cell fields (`material`, `temp`, `moisture`).
"""

import jax
import jax.numpy as jnp

from ..cells import FACE_NEIGHBOR_SLICES, Cells
from ..chemistry import Chemistry
from ..schema.base import POWDER

_MAX_PAIR_SHARE = 0.125
_SOAK_SIDE = 0.25
_SOAK_ABOVE = 0.50
_UP_NEIGHBOR_IDX = 2  # FACE_NEIGHBOR_SLICES[2] is the +y neighbor directly above.
_INV_255 = 1.0 / 255.0


def _neighbor_flags(pad_mat: jax.Array, chem: Chemistry) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(has_src, src_above, exposed)` from one edge-padded uint8 material grid."""
    src_tbl, empty_tbl = chem.water_source, chem.empty
    first = pad_mat[FACE_NEIGHBOR_SLICES[0]]
    has_src = src_tbl[first]
    exposed = empty_tbl[first]
    for sl in FACE_NEIGHBOR_SLICES[1:]:
        nbr = pad_mat[sl]
        has_src = has_src | src_tbl[nbr]
        exposed = exposed | empty_tbl[nbr]
    src_above = src_tbl[pad_mat[FACE_NEIGHBOR_SLICES[_UP_NEIGHBOR_IDX]]]
    return has_src, src_above, exposed


def _diffuse_moisture(
    moist: jax.Array, mat: jax.Array, pad_mat: jax.Array, cap: jax.Array, chem: Chemistry
) -> jax.Array:
    """Return conservative 6-neighbor capillary diffusion delta over porous cells."""
    sat = jnp.where(cap > 0.0, moist / jnp.where(cap > 0.0, cap, 1.0), 0.0)
    pad_sat = jnp.pad(sat, 1, mode="edge")
    pair_g = chem.moisture_pair_g
    delta = jnp.zeros_like(moist)
    for sl in FACE_NEIGHBOR_SLICES:
        delta = delta + pair_g[mat, pad_mat[sl]] * (pad_sat[sl] - sat)
    return delta


def _stochastic_u8(values: jax.Array, key: jax.Array) -> jax.Array:
    """Unbiased stochastic rounding of `[0, 1]` floats to `uint8` (`0..255`)."""
    scaled = jnp.clip(values * 255.0, 0.0, 255.0)
    lo = jnp.floor(scaled)
    frac = scaled - lo
    bump = (jax.random.uniform(key, scaled.shape) < frac).astype(jnp.float32)
    return jnp.clip(lo + bump, 0.0, 255.0).astype(jnp.uint8)


def moisture_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells after source soaking, conservative wicking, and surface evaporation."""
    del phase
    if cells.moisture is None:
        return cells
    # Keep XLA CPU from duplicating upstream life_pass fusions across our 6-neighbor stencil slices
    # (checked by tests/python/performance/check_stage1.py).
    mat, cur_moist, cur_temp = jax.lax.optimization_barrier((cells.material, cells.moisture, cells.temp))
    cap = chem.water_capacity[mat].astype(jnp.float32)
    evap = chem.evap_rate[mat].astype(jnp.float32)
    moist = jnp.minimum(cur_moist.astype(jnp.float32) * jnp.float32(_INV_255), cap)

    pad_mat = jnp.pad(mat, 1, mode="edge")
    has_src, src_above, exposed = _neighbor_flags(pad_mat, chem)
    soak = jnp.where(src_above, jnp.float32(_SOAK_ABOVE), jnp.float32(_SOAK_SIDE))
    moist = jnp.where(has_src & (cap > 0.0), moist + (cap - moist) * soak, moist)

    moist = jnp.clip(moist + _diffuse_moisture(moist, mat, pad_mat, cap, chem), 0.0, cap)

    temp_scale = jnp.clip(cur_temp.astype(jnp.float32) * jnp.float32(1.0 / 20.0), 0.1, 3.0)
    moist = jnp.where(exposed & ~has_src, jnp.maximum(0.0, moist - evap * temp_scale), moist)

    return cells.replace(moisture=_stochastic_u8(moist, key))


def hydrate_cells(
    cells: Cells, chem: Chemistry, *, steps: int = 12, ground_saturation: float = 0.0, seed: int = 0
) -> Cells:
    """Seed porous powder ground at `ground_saturation` and run `steps` capillary moisture passes."""
    if cells.moisture is None:
        return cells
    if ground_saturation > 0.0:
        is_ground = chem.state[cells.material] == POWDER
        cap_u8 = jnp.clip(
            jnp.rint(chem.water_capacity[cells.material].astype(jnp.float32) * float(ground_saturation) * 255.0),
            0.0,
            255.0,
        ).astype(jnp.uint8)
        cells = cells.replace(moisture=jnp.where(is_ground, jnp.maximum(cells.moisture, cap_u8), cells.moisture))
    key = jax.random.PRNGKey(int(seed))
    for i in range(int(steps)):
        cells = moisture_pass(cells, chem, jax.random.fold_in(key, i), 0)
    return cells
