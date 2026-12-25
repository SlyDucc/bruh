"""React pass: contact reactions inside 2x2x2 blocks (ADR 0012, sections 3 and 7).

The rules are in `docs/explanation/material-world-physics.md` ("Pass order and rates"). This module also fixes these
details:

- Flat cell indices are paired once, so material, temperature, charge and burn use the same pairing. Only material
  is joined back into grid order.
- The pairing axis is `phase % 3` (0 is x, 1 is y, and 2 is z). The first cell of a pair has the lower coordinate
  along the axis, and corner `idx = (dx << 2) | (dy << 1) | dz`. The axis may be a traced scalar, so one body
  stacks the three axis candidates for each pair side and `jax.numpy.where` selects.
- Slots are tried in order `k = 0, 1`, with one draw per slot per pair. The first slot that matches and passes its
  draw fires. Both cell temperatures must lie in `[temp_lo, temp_hi]`, and both cells must meet the charged and
  burning requirements (-1 is any, 0 means zero, and 1 means nonzero; burning means burn > 0). An empty slot has
  chance 0. A product of -1 means that the cell keeps its own material.
- Only the ordered pair as placed is looked up. The compiler fills the mirrored slot of a two-way reaction with
  swapped products, so a reversed pair fires through the same lookup. A one-way reaction never fires in reverse.
- Pairs that would cross a toroidal wrap edge are gated off by the `block_valid_axes` masks.
- A cell whose material changes gets age 0 and burn 0. Temperature and charge never change in this pass.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells, block_offset, block_valid_axes, from_corners, to_corners
from ..chemistry import Chemistry


def _select_pairs(corners: tuple[jax.Array, ...], axis: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return the first and second pair arrays for the pairing axis.

    Each result has shape `(BX, BY, BZ, 4)`. The last axis holds the
    4 pairs in the order of the other two corner coordinates, as the
    old blocked flatten did. The axis may be traced, so `where`
    selects among the three stacked candidates.
    """
    first_x = jnp.stack((corners[0], corners[1], corners[2], corners[3]), axis=-1)
    first_y = jnp.stack((corners[0], corners[1], corners[4], corners[5]), axis=-1)
    first_z = jnp.stack((corners[0], corners[2], corners[4], corners[6]), axis=-1)
    second_x = jnp.stack((corners[4], corners[5], corners[6], corners[7]), axis=-1)
    second_y = jnp.stack((corners[2], corners[3], corners[6], corners[7]), axis=-1)
    second_z = jnp.stack((corners[1], corners[3], corners[5], corners[7]), axis=-1)
    first = jnp.where(axis == 0, first_x, jnp.where(axis == 1, first_y, first_z))
    second = jnp.where(axis == 0, second_x, jnp.where(axis == 1, second_y, second_z))
    return first, second


def _merge_pairs(first: jax.Array, second: jax.Array, axis: jax.Array) -> tuple[jax.Array, ...]:
    """Return the 8 corner arrays rebuilt from the pair arrays.

    Corner `idx` follows `idx = (dx << 2) | (dy << 1) | dz`. Each
    axis candidate places the first and second pair values at its
    corners, and `where` selects with the traced axis.
    """
    f = tuple(first[..., index] for index in range(4))
    s = tuple(second[..., index] for index in range(4))
    ax0 = (f[0], f[1], f[2], f[3], s[0], s[1], s[2], s[3])
    ax1 = (f[0], f[1], s[0], s[1], f[2], f[3], s[2], s[3])
    ax2 = (f[0], s[0], f[1], s[1], f[2], s[2], f[3], s[3])
    return tuple(jnp.where(axis == 0, ax0[index], jnp.where(axis == 1, ax1[index], ax2[index])) for index in range(8))


def _tables(chem: Chemistry, first: jax.Array, second: jax.Array) -> tuple[jax.Array, ...]:
    """Return the reaction tables for an ordered material pair, per pair cell."""
    return (
        chem.prod_a[first, second],
        chem.prod_b[first, second],
        chem.chance[first, second],
        chem.temp_lo[first, second],
        chem.temp_hi[first, second],
        chem.charged_req[first, second],
        chem.burning_req[first, second],
    )


def _req_ok(req: jax.Array, is_true: jax.Array) -> jax.Array:
    """Return where a -1, 0, or 1 requirement holds for a boolean condition."""
    return (req == -1) | ((req == 0) & ~is_true) | ((req == 1) & is_true)


def _eligible(
    tables: tuple[jax.Array, ...],
    temp_1: jax.Array,
    temp_2: jax.Array,
    charge_1: jax.Array,
    charge_2: jax.Array,
    burn_1: jax.Array,
    burn_2: jax.Array,
) -> jax.Array:
    """Return where a slot matches the limits and requirements of both cells."""
    _, _, chance, temp_lo, temp_hi, charged_req, burning_req = tables
    temp_ok = (
        (temp_lo <= temp_1[..., None])
        & (temp_1[..., None] <= temp_hi)
        & (temp_lo <= temp_2[..., None])
        & (temp_2[..., None] <= temp_hi)
    )
    return (
        (chance > 0)
        & temp_ok
        & _req_ok(charged_req, (charge_1 != 0)[..., None])
        & _req_ok(charged_req, (charge_2 != 0)[..., None])
        & _req_ok(burning_req, (burn_1 > 0)[..., None])
        & _req_ok(burning_req, (burn_2 > 0)[..., None])
    )


def _fire_first(
    prod_first: jax.Array,
    prod_second: jax.Array,
    chance: jax.Array,
    eligible: jax.Array,
    draws: jax.Array,
    fired: jax.Array,
    new_1: jax.Array,
    new_2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    for slot in range(int(chance.shape[-1])):
        fire = eligible[..., slot] & (draws[..., slot] < chance[..., slot]) & ~fired
        target_1 = prod_first[..., slot]
        target_2 = prod_second[..., slot]
        new_1 = jnp.where(fire & (target_1 >= 0), target_1, new_1)
        new_2 = jnp.where(fire & (target_2 >= 0), target_2, new_2)
        fired = fired | fire
    return new_1, new_2, fired


def react_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Return new cells with contact reactions applied inside each block.

    The rules are in the module docstring. The phase may be a traced scalar: no Python control flow reads a traced
    value, and eager and jitted results agree bit for bit.
    """
    axis = jnp.asarray(phase, jnp.int32) % 3
    offset = block_offset(phase)
    indices = jnp.arange(cells.material.size, dtype=jnp.int32).reshape(cells.material.shape)
    first, second = _select_pairs(to_corners(indices, offset), axis)

    def pairs(field):
        flat = field.ravel()
        return flat[first], flat[second]

    mat_1, mat_2 = pairs(cells.material)
    temp_1, temp_2 = pairs(cells.temp)
    charge_1, charge_2 = pairs(cells.charge)
    burn_1, burn_2 = pairs(cells.burn)
    mat_1 = mat_1.astype(jnp.int32)
    mat_2 = mat_2.astype(jnp.int32)
    tables_a = _tables(chem, mat_1, mat_2)
    pair_shape = mat_1.shape
    slot_count = int(chem.chance.shape[2])
    draws_a = _reaction_draws(key, pair_shape, slot_count)
    limits = (temp_1, temp_2, charge_1, charge_2, burn_1, burn_2)
    ok_x, ok_y, ok_z = block_valid_axes(cells.material.shape, offset)
    pair_valid = jnp.where(axis == 0, ok_x, jnp.where(axis == 1, ok_y, ok_z))[..., None, None]
    eligible_a = _eligible(tables_a, *limits) & pair_valid
    fired = jnp.zeros(pair_shape, dtype=bool)
    new_1, new_2, fired = _fire_first(tables_a[0], tables_a[1], tables_a[2], eligible_a, draws_a, fired, mat_1, mat_2)
    material = from_corners(_merge_pairs(new_1, new_2, axis), offset).astype(cells.material.dtype)
    return _apply_products(cells, material)


def _apply_products(cells: Cells, material: jax.Array) -> Cells:
    """Reset counters and moisture only for sites whose material changed."""
    changed = material != cells.material
    return cells.replace(
        material=material,
        age=jnp.where(changed, 0, cells.age),
        burn=jnp.where(changed, 0, cells.burn),
        moisture=None if cells.moisture is None else jnp.where(changed, jnp.uint8(0), cells.moisture),
    )


def _reaction_draws(key, pair_shape, slot_count):
    """Preserve the original draw for each pair and slot in both implementations."""
    return jax.random.uniform(jax.random.split(key, 2)[0], pair_shape + (slot_count,))


def cuda_react_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Choose the first eligible reaction on each shifted pair using CUDA."""
    pair_shape = (*(size // 2 for size in cells.material.shape), 4)
    draws = _reaction_draws(key, pair_shape, chem.chance.shape[-1])
    call = jax.ffi.ffi_call("enn_react", jax.ShapeDtypeStruct.like(cells.material), vmap_method="broadcast_all")
    material = call(
        cells.material,
        cells.temp,
        cells.charge,
        cells.burn,
        jnp.asarray(phase, jnp.int32),
        draws,
        chem.prod_a,
        chem.prod_b,
        chem.chance,
        chem.temp_lo,
        chem.temp_hi,
        chem.charged_req,
        chem.burning_req,
    )
    return _apply_products(cells, material)
