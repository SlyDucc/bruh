"""React pass: contact reactions inside 2x2x2 blocks (ADR 0012, sections 3 and 7).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
reaction arrays of the chemistry: `prod_a`, `prod_b`, `chance`,
`temp_lo`, `temp_hi`, `charged_req`, `burning_req`, and `one_way`.

The grid fields are rolled by the negative block offset for the
phase, reshaped into blocks with axes `(BX, BY, BZ, dx, dy, dz)`,
and rolled back at the end. Age is rolled as well, so that a changed
cell can reset its age in block coordinates. Temperature and charge
are read only. They stay at their positions, so this pass returns
only new `material`, `age`, and `burn` fields.

Pairing: each cell pairs with one partner along a single axis per
tick. The axis is `phase % 3` (0 is x, 1 is y, and 2 is z), so all
contact directions occur over ticks. The pairs are the 4 pairs along
that axis inside each block. The first cell of a pair is the cell at
the lower coordinate along the axis.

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
the products are swapped. B uses its own draw array. When B fires,
the first cell takes `prod_b` of the B slot and the second cell
takes `prod_a` of the B slot. An empty A slot mirrors nothing, so a
one-way reaction never fires in reverse. The compiler also fills
the mirrored slot of a two-way reaction, so a reversed pair fires
through direction A with the swapped products.

When a reaction changes the material of a cell, that cell gets age
0 and burn 0. A cell whose material stays the same keeps its age
and its burn. Temperature and charge never change in this pass.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells, block_offset
from ..chemistry import Chemistry


def _to_blocks(array: jax.Array, offset: tuple) -> jax.Array:
    """Roll by the negative offset and reshape into blocks for a grid array.

    The offset entries may be traced scalars, so each axis rolls on
    its own with its traced shift, as in the move pass.
    """
    rolled = array
    for axis in (0, 1, 2):
        rolled = jnp.roll(rolled, shift=-offset[axis], axis=axis)
    size_x, size_y, size_z = (int(size) for size in array.shape)
    blocked = rolled.reshape(size_x // 2, 2, size_y // 2, 2, size_z // 2, 2)
    return blocked.transpose(0, 2, 4, 1, 3, 5)


def _from_blocks(blocks: jax.Array, offset: tuple) -> jax.Array:
    """Undo the block reshape and roll back by the positive offset."""
    unblocked = blocks.transpose(0, 3, 1, 4, 2, 5)
    flat = unblocked.reshape(int(blocks.shape[0]) * 2, int(blocks.shape[1]) * 2, int(blocks.shape[2]) * 2)
    rolled = flat
    for axis in (0, 1, 2):
        rolled = jnp.roll(rolled, shift=offset[axis], axis=axis)
    return rolled


def _first(blocks: jax.Array, axis: int) -> jax.Array:
    """Return the first cell of each pair along the pairing axis."""
    if axis == 0:
        return blocks[:, :, :, 0, :, :]
    if axis == 1:
        return blocks[:, :, :, :, 0, :]
    return blocks[:, :, :, :, :, 0]


def _second(blocks: jax.Array, axis: int) -> jax.Array:
    """Return the second cell of each pair along the pairing axis."""
    if axis == 0:
        return blocks[:, :, :, 1, :, :]
    if axis == 1:
        return blocks[:, :, :, :, 1, :]
    return blocks[:, :, :, :, :, 1]


def _with_pair(blocks: jax.Array, axis: int, first: jax.Array, second: jax.Array) -> jax.Array:
    """Write new first and second pair cells back into blocked arrays."""
    if axis == 0:
        blocks = blocks.at[:, :, :, 0, :, :].set(first)
        return blocks.at[:, :, :, 1, :, :].set(second)
    if axis == 1:
        blocks = blocks.at[:, :, :, :, 0, :].set(first)
        return blocks.at[:, :, :, :, 1, :].set(second)
    blocks = blocks.at[:, :, :, :, :, 0].set(first)
    return blocks.at[:, :, :, :, :, 1].set(second)


def _flatten_pair(values: jax.Array) -> jax.Array:
    """Flatten the last two pair axes of a blocked slice to one pair axis."""
    return values.reshape(values.shape[:3] + (4,))


def _unflatten_pair(values: jax.Array) -> jax.Array:
    """Restore the pair axes of a blocked slice from the pair axis."""
    return values.reshape(values.shape[:3] + (2, 2))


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


def _matching(tables_a: tuple[jax.Array, ...], tables_b: tuple[jax.Array, ...]) -> jax.Array:
    """Return where a B slot mirrors an A slot that can apply in reverse.

    The A slot must have chance > 0 and `one_way` false. Chance, the
    temperature range, and both requirements are equal. The B
    products must be the A products swapped. An empty slot has
    chance 0, so it mirrors nothing.
    """
    prod_a_a, prod_b_a, chance_a, temp_lo_a, temp_hi_a, charged_a, burning_a, one_way_a = tables_a
    prod_a_b, prod_b_b, chance_b, temp_lo_b, temp_hi_b, charged_b, burning_b, _ = tables_b
    matched = jnp.zeros(chance_b.shape, dtype=bool)
    for slot_b in range(int(chance_b.shape[-1])):
        for slot_a in range(int(chance_a.shape[-1])):
            same = (
                (chance_b[..., slot_b] == chance_a[..., slot_a])
                & (temp_lo_b[..., slot_b] == temp_lo_a[..., slot_a])
                & (temp_hi_b[..., slot_b] == temp_hi_a[..., slot_a])
                & (charged_b[..., slot_b] == charged_a[..., slot_a])
                & (burning_b[..., slot_b] == burning_a[..., slot_a])
                & (prod_a_b[..., slot_b] == prod_b_a[..., slot_a])
                & (prod_b_b[..., slot_b] == prod_a_a[..., slot_a])
                & (chance_a[..., slot_a] > 0)
                & ~one_way_a[..., slot_a]
            )
            matched = matched.at[..., slot_b].set(matched[..., slot_b] | same)
    return matched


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
    `jax.jit`. The pairing axis then selects one of three static
    branches with `jax.lax.switch`, so no Python control flow reads
    a traced value. Each branch is the same computation with a
    fixed axis, so eager and jitted results agree bit for bit.
    """
    axis = jnp.asarray(phase, jnp.int32) % 3
    branches = [lambda cells, a=a: _react_with_axis(cells, chem, key, phase, a) for a in (0, 1, 2)]
    return jax.lax.switch(axis, branches, cells)


def _react_with_axis(
    cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array, axis: int
) -> Cells:
    """Return new cells with reactions applied for one fixed pairing axis."""
    offset = block_offset(phase)
    material = _to_blocks(cells.material, offset)
    temp = _to_blocks(cells.temp, offset)
    charge = _to_blocks(cells.charge, offset)
    burn = _to_blocks(cells.burn, offset)
    age = _to_blocks(cells.age, offset)
    mat_1 = _flatten_pair(_first(material, axis)).astype(jnp.int32)
    mat_2 = _flatten_pair(_second(material, axis)).astype(jnp.int32)
    temp_1 = _flatten_pair(_first(temp, axis))
    temp_2 = _flatten_pair(_second(temp, axis))
    charge_1 = _flatten_pair(_first(charge, axis))
    charge_2 = _flatten_pair(_second(charge, axis))
    burn_1 = _flatten_pair(_first(burn, axis))
    burn_2 = _flatten_pair(_second(burn, axis))
    age_1 = _flatten_pair(_first(age, axis))
    age_2 = _flatten_pair(_second(age, axis))
    tables_a = _tables(chem, mat_1, mat_2)
    tables_b = _tables(chem, mat_2, mat_1)
    pair_shape = mat_1.shape
    slot_count = int(chem.chance.shape[2])
    key_a, key_b = jax.random.split(key, 2)
    draws_a = jax.random.uniform(key_a, pair_shape + (slot_count,))
    draws_b = jax.random.uniform(key_b, pair_shape + (slot_count,))
    limits = (temp_1, temp_2, charge_1, charge_2, burn_1, burn_2)
    eligible_a = _eligible(tables_a, *limits)
    eligible_b = _eligible(tables_b, *limits) & _matching(tables_a, tables_b)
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
    material = _with_pair(
        material,
        axis,
        _unflatten_pair(new_1.astype(material.dtype)),
        _unflatten_pair(new_2.astype(material.dtype)),
    )
    age = _with_pair(age, axis, _unflatten_pair(new_age_1), _unflatten_pair(new_age_2))
    burn = _with_pair(burn, axis, _unflatten_pair(new_burn_1), _unflatten_pair(new_burn_2))
    return cells.replace(
        material=_from_blocks(material, offset),
        age=_from_blocks(age, offset),
        burn=_from_blocks(burn, offset),
    )
