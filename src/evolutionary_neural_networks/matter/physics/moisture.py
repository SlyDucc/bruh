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
from ..draws import uniform
from ..schema.base import POWDER

_MAX_PAIR_SHARE = 0.125
_SOAK_SIDE = 0.25
_SOAK_ABOVE = 0.50
_UP_NEIGHBOR_IDX = 2  # FACE_NEIGHBOR_SLICES[2] is the +y neighbor directly above.
_INV_255 = 1.0 / 255.0


def _neighbor_flags(
    pad_mat: jax.Array, src_tbl: jax.Array, empty_tbl: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return `(has_src, src_above, exposed)` from one edge-padded uint8 material grid.

    Each cell looks up both flags once and packs them into one byte, so the six neighbors need no lookup of their
    own (proof: tests/python/proofs/test_moisture_proofs.py).
    """
    flags = (src_tbl.astype(jnp.uint8) | (empty_tbl.astype(jnp.uint8) << 1))[pad_mat]
    around = flags[FACE_NEIGHBOR_SLICES[0]]
    for sl in FACE_NEIGHBOR_SLICES[1:]:
        around = around | flags[sl]
    above = flags[FACE_NEIGHBOR_SLICES[_UP_NEIGHBOR_IDX]]
    return (around & 1) != 0, (above & 1) != 0, (around & 2) != 0


def _diffuse_moisture(
    moist: jax.Array, mat: jax.Array, pad_mat: jax.Array, cap: jax.Array, pair_g: jax.Array
) -> jax.Array:
    """Return conservative 6-neighbor capillary diffusion delta over porous cells."""
    sat = jnp.where(cap > 0.0, moist / jnp.where(cap > 0.0, cap, 1.0), 0.0)
    pad_sat = jnp.pad(sat, 1, mode="edge")
    delta = jnp.zeros_like(moist)
    for sl in FACE_NEIGHBOR_SLICES:
        delta = delta + pair_g[mat, pad_mat[sl]] * (pad_sat[sl] - sat)
    return delta


def _stochastic_u8(values: jax.Array, key: jax.Array) -> jax.Array:
    """Unbiased stochastic rounding of `[0, 1]` floats to `uint8` (`0..255`)."""
    scaled = jnp.clip(values * 255.0, 0.0, 255.0)
    lo = jnp.floor(scaled)
    frac = scaled - lo
    bump = (uniform(key, scaled.shape) < frac).astype(jnp.float32)
    return jnp.clip(lo + bump, 0.0, 255.0).astype(jnp.uint8)


def _step_moisture(
    mat: jax.Array,
    cur_moist: jax.Array,
    cur_temp: jax.Array,
    water_capacity: jax.Array,
    evap_rate: jax.Array,
    water_source: jax.Array,
    empty: jax.Array,
    pair_g: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """Return updated `uint8` moisture after one soaking, wicking, and evaporation step."""
    cap = water_capacity[mat].astype(jnp.float32)
    evap = evap_rate[mat].astype(jnp.float32)
    moist = jnp.minimum(cur_moist.astype(jnp.float32) * jnp.float32(_INV_255), cap)

    pad_mat = jnp.pad(mat, 1, mode="edge")
    has_src, src_above, exposed = _neighbor_flags(pad_mat, water_source, empty)
    soak = jnp.where(src_above, jnp.float32(_SOAK_ABOVE), jnp.float32(_SOAK_SIDE))
    moist = jnp.where(has_src & (cap > 0.0), moist + (cap - moist) * soak, moist)

    moist = jnp.clip(moist + _diffuse_moisture(moist, mat, pad_mat, cap, pair_g), 0.0, cap)

    temp_scale = jnp.clip(cur_temp.astype(jnp.float32) * jnp.float32(1.0 / 20.0), 0.1, 3.0)
    moist = jnp.where(exposed & ~has_src, jnp.maximum(0.0, moist - evap * temp_scale), moist)
    return _stochastic_u8(moist, key)


def moisture_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells after source soaking, conservative wicking, and surface evaporation."""
    del phase
    if cells.moisture is None:
        return cells
    # Keep XLA CPU from duplicating upstream life_pass fusions across our 6-neighbor stencil slices
    # (checked by tests/python/performance/check_stage1.py).
    mat, cur_moist, cur_temp = jax.lax.optimization_barrier((cells.material, cells.moisture, cells.temp))
    new_moist = _step_moisture(
        mat,
        cur_moist,
        cur_temp,
        chem.water_capacity,
        chem.evap_rate,
        chem.water_source,
        chem.empty,
        chem.moisture_pair_g,
        key,
    )
    return cells.replace(moisture=new_moist)


@jax.jit
def _hydrate_moisture_jit(
    mat: jax.Array,
    temp: jax.Array,
    moisture: jax.Array,
    state: jax.Array,
    water_capacity: jax.Array,
    evap_rate: jax.Array,
    water_source: jax.Array,
    empty: jax.Array,
    pair_g: jax.Array,
    steps: jax.Array,
    ground_saturation: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """Compiled ground seeding and `steps`-iteration capillary hydration loop."""
    is_ground = state[mat] == POWDER
    cap_u8 = jnp.clip(
        jnp.rint(water_capacity[mat].astype(jnp.float32) * ground_saturation * 255.0),
        0.0,
        255.0,
    ).astype(jnp.uint8)
    seeded = jnp.where((ground_saturation > 0.0) & is_ground, jnp.maximum(moisture, cap_u8), moisture)

    def body(i: jax.Array, cur: jax.Array) -> jax.Array:
        return _step_moisture(
            mat, cur, temp, water_capacity, evap_rate, water_source, empty, pair_g, jax.random.fold_in(key, i)
        )

    return jax.lax.fori_loop(jnp.int32(0), steps, body, seeded)


def hydrate_cells(
    cells: Cells, chem: Chemistry, *, steps: int = 12, ground_saturation: float = 0.0, seed: int = 0
) -> Cells:
    """Seed porous powder ground at `ground_saturation` and run `steps` capillary moisture passes."""
    if cells.moisture is None:
        return cells
    n_steps = int(steps)
    sat = float(ground_saturation)
    if n_steps <= 0 and sat <= 0.0:
        return cells
    new_moist = _hydrate_moisture_jit(
        cells.material,
        cells.temp,
        cells.moisture,
        chem.state,
        chem.water_capacity,
        chem.evap_rate,
        chem.water_source,
        chem.empty,
        chem.moisture_pair_g,
        jnp.int32(max(0, n_steps)),
        jnp.float32(sat),
        jax.random.PRNGKey(int(seed)),
    )
    return cells.replace(moisture=new_moist)
