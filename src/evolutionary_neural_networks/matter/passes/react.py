"""React pass: contact reactions inside 2x2x2 blocks (ADR 0012, sections 3 and 7).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
reaction arrays of the chemistry: `prod_a`, `prod_b`, `chance`,
`temp_lo`, `temp_hi`, `charged_req`, `burning_req`, and `one_way`.

Each grid field is split into its 8 corner arrays by
`to_corners`. Temperature and charge are read only. They stay at
their positions, so this pass returns only new `material`, `age`,
and `burn` fields, joined back by `from_corners`.

Pairing: each cell pairs with one partner along a single axis per
tick. The axis is `phase % 3` (0 is x, 1 is y, and 2 is z), so all
contact directions occur over ticks. The pairs are the 4 pairs along
that axis inside each block. The first cell of a pair is the cell at
the lower coordinate along the axis. Corner `idx` follows
`idx = (dx << 2) | (dy << 1) | dz`. The pairing axis may be a traced
scalar, so one body stacks the three axis candidates for each pair
side and `jax.numpy.where` selects with the traced axis, so the
graph has a single body.

Direction A is the table for the ordered pair as placed. Slots are
tried in order `k = 0, 1`. The first slot that matches and passes its
chance draw fires. A slot matches only when both cells satisfy every
limit. Both cell temperatures must lie in `[temp_lo, temp_hi]`. The
charged requirement must hold for both cells (-1 is any, 0 means
charge 0, and 1 means charge nonzero). The burning requirement must
hold for both cells in the same way, with burning meaning burn > 0.
An empty slot has chance 0 and never matches. A product of -1 means
that the cell keeps its own material.

If no A slot fires, direction B is tried. B may fire only through a
slot that mirrors an A slot with chance > 0 and `one_way` false: the
chance, the temperature range, and both requirements are equal, and
the products are swapped. The compiler precomputes that test as
`mirror_ok`, so B reads `mirror_ok[mat_2, mat_1]` directly. B uses
its own draw array. When B fires, the first cell takes `prod_b` of
the B slot and the second cell takes `prod_a` of the B slot. An
empty A slot mirrors nothing, so a one-way reaction never fires in
reverse. The compiler also fills the mirrored slot of a two-way
reaction, so a reversed pair fires through direction A with the
swapped products.

When a reaction changes the material of a cell, that cell gets age
0 and burn 0. A cell whose material stays the same keeps its age
and its burn. Temperature and charge never change in this pass.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells, block_offset, from_corners, to_corners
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
        chem.one_way[first, second],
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
    _, _, chance, temp_lo, temp_hi, charged_req, burning_req, _ = tables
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
    swapped: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply the first matching slot that passes its draw, in slot order."""
    for slot in range(int(chance.shape[-1])):
        fire = eligible[..., slot] & (draws[..., slot] < chance[..., slot]) & ~fired
        target_1 = prod_second[..., slot] if swapped else prod_first[..., slot]
        target_2 = prod_first[..., slot] if swapped else prod_second[..., slot]
        new_1 = jnp.where(fire & (target_1 >= 0), target_1, new_1)
        new_2 = jnp.where(fire & (target_2 >= 0), target_2, new_2)
        fired = fired | fire
    return new_1, new_2, fired


def react_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Return new cells with contact reactions applied inside each block.

    Pairs run along axis `phase % 3`. Direction A is tried first, in
    slot order. Direction B is tried next, through matching slots
    only. Both cells must satisfy all limits of a slot. A cell whose
    material changes gets age 0 and burn 0. Every other field stays
    at its position.

    The phase may be a traced scalar, as the step passes under
    `jax.jit`. The corner helpers roll by the traced offset bits,
    and the pair selection and merge use `where` on the traced
    axis, so no Python control flow reads a traced value. Eager and
    jitted results agree bit for bit.
    """
    axis = jnp.asarray(phase, jnp.int32) % 3
    offset = block_offset(phase)
    mat_1, mat_2 = _select_pairs(to_corners(cells.material, offset), axis)
    temp_1, temp_2 = _select_pairs(to_corners(cells.temp, offset), axis)
    charge_1, charge_2 = _select_pairs(to_corners(cells.charge, offset), axis)
    burn_1, burn_2 = _select_pairs(to_corners(cells.burn, offset), axis)
    age_1, age_2 = _select_pairs(to_corners(cells.age, offset), axis)
    mat_1 = mat_1.astype(jnp.int32)
    mat_2 = mat_2.astype(jnp.int32)
    tables_a = _tables(chem, mat_1, mat_2)
    tables_b = _tables(chem, mat_2, mat_1)
    pair_shape = mat_1.shape
    slot_count = int(chem.chance.shape[2])
    key_a, key_b = jax.random.split(key, 2)
    draws_a = jax.random.uniform(key_a, pair_shape + (slot_count,))
    draws_b = jax.random.uniform(key_b, pair_shape + (slot_count,))
    limits = (temp_1, temp_2, charge_1, charge_2, burn_1, burn_2)
    eligible_a = _eligible(tables_a, *limits)
    eligible_b = _eligible(tables_b, *limits) & chem.mirror_ok[mat_2, mat_1]
    fired = jnp.zeros(pair_shape, dtype=bool)
    new_1, new_2, fired = _fire_first(
        tables_a[0], tables_a[1], tables_a[2], eligible_a, draws_a, fired, mat_1, mat_2, False
    )
    new_1, new_2, fired = _fire_first(
        tables_b[0], tables_b[1], tables_b[2], eligible_b, draws_b, fired, new_1, new_2, True
    )
    new_age_1 = jnp.where(new_1 != mat_1, 0, age_1)
    new_age_2 = jnp.where(new_2 != mat_2, 0, age_2)
    new_burn_1 = jnp.where(new_1 != mat_1, 0, burn_1)
    new_burn_2 = jnp.where(new_2 != mat_2, 0, burn_2)
    return cells.replace(
        material=from_corners(_merge_pairs(new_1, new_2, axis), offset).astype(cells.material.dtype),
        age=from_corners(_merge_pairs(new_age_1, new_age_2, axis), offset),
        burn=from_corners(_merge_pairs(new_burn_1, new_burn_2, axis), offset),
    )
