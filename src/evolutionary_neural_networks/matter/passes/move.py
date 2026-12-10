"""Move pass: gravity and flow by exchange inside 2x2x2 blocks (ADR 0012, sections 3 and 4).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
`state`, `density`, and `spread_chance` arrays of the chemistry,
plus the per-cell temperature for gas density.

The grid is rolled by the negative block offset, reshaped into
blocks with axes `(BX, BY, BZ, dx, dy, dz)`, and rolled back at the
end. A seeded bit per block mirrors the inner x and z axes before
the rules and undoes the mirror after the rules. Rules then run in
a fixed static order: vertical swaps, diagonal slides, then
sideways swaps. A moved mask gives each cell at most one swap per
tick.

The moving fields `material`, `temp`, `charge`, `burn`, and `age`
form one payload that travels through the block layout. Every swap
exchanges whole payload cells, so temperature and the other
per-cell fields move with their matter. `light`, `odor`, and
`sound` are fields of space and stay at their positions.

Gas density depends on temperature: a gas cell uses the effective
density `density * 293.15 / (temp + 273.15)` with temp clamped to
at least -200 degrees. Other states use density as is. So hot gas
rises and cold gas sinks. A gas source also swaps sideways with
any gas cell of a different material, whatever the density order.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells, block_offset
from ..chemistry import Chemistry
from ..schema import GAS, LIQUID, POWDER, SOLID

Pos = tuple[int, int, int]
# One payload cell per field, in this order: material, temp, charge, burn, age.
Payload = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
_REF_TEMP_K = 293.15


def _to_blocks(values: jax.Array, offset: tuple) -> jax.Array:
    """Roll by the negative offset and reshape into blocks for a grid array.

    The offset entries may be traced scalars, so each axis rolls on
    its own with its traced shift.
    """
    rolled = values
    for axis in (0, 1, 2):
        rolled = jnp.roll(rolled, shift=-offset[axis], axis=axis)
    size_x, size_y, size_z = (int(size) for size in values.shape)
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


def _mirror(blocks: jax.Array, bit: jax.Array) -> jax.Array:
    """Reverse the inner x and z axes in blocks whose seeded bit is set."""
    flipped = jnp.flip(jnp.flip(blocks, axis=3), axis=5)
    return jnp.where(bit[:, :, :, None, None, None], flipped, blocks)


def _cell(blocks: jax.Array, pos: Pos) -> jax.Array:
    """Return one inner position of every block as a `(BX, BY, BZ)` array."""
    return blocks[:, :, :, pos[0], pos[1], pos[2]]


def _movable(chem: Chemistry, material: jax.Array) -> jax.Array:
    """Return where a material is movable, meaning its state is not solid."""
    return chem.state[material] != SOLID


def _eff_density(chem: Chemistry, material: jax.Array, temp: jax.Array) -> jax.Array:
    """Return the effective density of cells from material and temperature.

    Gas cells scale density by `293.15 / (temp + 273.15)` with temp
    clamped to at least -200 degrees. Other states use density.
    """
    temp_f32 = temp.astype(jnp.float32)
    factor = _REF_TEMP_K / (jnp.maximum(temp_f32, -200.0) + 273.15)
    return jnp.where(chem.state[material] == GAS, chem.density[material] * factor, chem.density[material])


def _swap(payload: Payload, moved: jax.Array, src: Pos, dst: Pos, do: jax.Array) -> tuple[Payload, jax.Array]:
    """Exchange the payload cells at two inner positions where `do` holds."""
    swapped: list[jax.Array] = []
    for blocks in payload:
        src_values = _cell(blocks, src)
        dst_values = _cell(blocks, dst)
        blocks = blocks.at[:, :, :, src[0], src[1], src[2]].set(jnp.where(do, dst_values, src_values))
        blocks = blocks.at[:, :, :, dst[0], dst[1], dst[2]].set(jnp.where(do, src_values, dst_values))
        swapped.append(blocks)
    moved = moved.at[:, :, :, src[0], src[1], src[2]].set(jnp.where(do, True, _cell(moved, src)))
    moved = moved.at[:, :, :, dst[0], dst[1], dst[2]].set(jnp.where(do, True, _cell(moved, dst)))
    return tuple(swapped), moved  # type: ignore[return-value]


def _pair_do(payload: Payload, moved: jax.Array, chem: Chemistry, src: Pos, dst: Pos, extra: jax.Array) -> jax.Array:
    """Return the swap condition for one ordered pair of inner positions."""
    src_mat = _cell(payload[0], src)
    dst_mat = _cell(payload[0], dst)
    src_eff = _eff_density(chem, src_mat, _cell(payload[1], src))
    dst_eff = _eff_density(chem, dst_mat, _cell(payload[1], dst))
    return (
        extra
        & _movable(chem, src_mat)
        & _movable(chem, dst_mat)
        & (dst_eff < src_eff)
        & ~_cell(moved, src)
        & ~_cell(moved, dst)
    )


def _vertical(payload: Payload, moved: jax.Array, chem: Chemistry) -> tuple[Payload, jax.Array]:
    """Rule (a): a denser movable upper cell swaps with the cell below it."""
    for dx in (0, 1):
        for dz in (0, 1):
            do = _pair_do(payload, moved, chem, (dx, 1, dz), (dx, 0, dz), jnp.ones(payload[0].shape[:3], dtype=bool))
            payload, moved = _swap(payload, moved, (dx, 1, dz), (dx, 0, dz), do)
    return payload, moved


def _diagonal(payload: Payload, moved: jax.Array, chem: Chemistry) -> tuple[Payload, jax.Array]:
    """Rule (b): an unsupported powder or liquid slides diagonally down."""
    for dx in (0, 1):
        for dz in (0, 1):
            for dst in ((dx ^ 1, 0, dz), (dx, 0, dz ^ 1), (dx ^ 1, 0, dz ^ 1)):
                payload, moved = _diagonal_try(payload, moved, chem, (dx, 1, dz), dst)
    return payload, moved


def _diagonal_try(payload: Payload, moved: jax.Array, chem: Chemistry, src: Pos, dst: Pos) -> tuple[Payload, jax.Array]:
    """Try one diagonal slide for every block and return the new block state."""
    src_mat = _cell(payload[0], src)
    below_mat = _cell(payload[0], (src[0], 0, src[2]))
    state = chem.state[src_mat]
    is_source = (state == POWDER) | (state == LIQUID)
    src_eff = _eff_density(chem, src_mat, _cell(payload[1], src))
    below_eff = _eff_density(chem, below_mat, _cell(payload[1], (src[0], 0, src[2])))
    lighter_below = _movable(chem, below_mat) & (below_eff < src_eff)
    supported = ~lighter_below
    do = _pair_do(payload, moved, chem, src, dst, is_source & supported)
    return _swap(payload, moved, src, dst, do)


def _sideways(payload: Payload, moved: jax.Array, chem: Chemistry, draws: jax.Array) -> tuple[Payload, jax.Array]:
    """Rule (c): a liquid or gas swaps sideways by its spread chance."""
    for dy in (0, 1):
        for dx in (0, 1):
            for dz in (0, 1):
                payload, moved = _sideways_try(payload, moved, chem, draws, (dx, dy, dz), (dx ^ 1, dy, dz))
                payload, moved = _sideways_try(payload, moved, chem, draws, (dx, dy, dz), (dx, dy, dz ^ 1))
    return payload, moved


def _sideways_try(
    payload: Payload, moved: jax.Array, chem: Chemistry, draws: jax.Array, src: Pos, dst: Pos
) -> tuple[Payload, jax.Array]:
    """Try one sideways swap for every block and return the new block state.

    A liquid source swaps only into a lighter cell. A gas source
    swaps with any gas cell of a different material, whatever the
    density order. Both still need the spread draw and the moved
    mask rules.
    """
    src_mat = _cell(payload[0], src)
    dst_mat = _cell(payload[0], dst)
    src_state = chem.state[src_mat]
    dst_state = chem.state[dst_mat]
    draw = draws[:, :, :, src[0], src[1], src[2]]
    extra = ((src_state == LIQUID) | (src_state == GAS)) & (draw < chem.spread_chance[src_mat])
    src_eff = _eff_density(chem, src_mat, _cell(payload[1], src))
    dst_eff = _eff_density(chem, dst_mat, _cell(payload[1], dst))
    liquid_ok = (src_state == LIQUID) & (dst_eff < src_eff)
    gas_ok = (src_state == GAS) & (dst_state == GAS) & (dst_mat != src_mat)
    do = (
        extra
        & (liquid_ok | gas_ok)
        & _movable(chem, src_mat)
        & _movable(chem, dst_mat)
        & ~_cell(moved, src)
        & ~_cell(moved, dst)
    )
    return _swap(payload, moved, src, dst, do)


def move_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Return new cells with payload cells exchanged by gravity and flow rules.

    The key is split into a mirror key and a sideways draw key. One
    sideways draw array covers every inner position, and one draw
    per source cell guards both sideways partner tries. The phase
    may be a Python int or a traced int32 scalar; the block offset
    rolls with traced shifts. `material`, `temp`, `charge`, `burn`,
    and `age` move together. `light`, `odor`, and `sound` stay.
    """
    offset = block_offset(phase)
    payload: Payload = (
        _to_blocks(cells.material, offset),
        _to_blocks(cells.temp, offset),
        _to_blocks(cells.charge, offset),
        _to_blocks(cells.burn, offset),
        _to_blocks(cells.age, offset),
    )
    mirror_key, sideways_key = jax.random.split(key, 2)
    mirror_bit = jax.random.uniform(mirror_key, payload[0].shape[:3]) < 0.5
    payload = tuple(_mirror(blocks, mirror_bit) for blocks in payload)  # type: ignore[assignment]
    moved = jnp.zeros(payload[0].shape, dtype=bool)
    payload, moved = _vertical(payload, moved, chem)
    payload, moved = _diagonal(payload, moved, chem)
    draws = jax.random.uniform(sideways_key, payload[0].shape)
    payload, moved = _sideways(payload, moved, chem, draws)
    payload = tuple(_mirror(blocks, mirror_bit) for blocks in payload)  # type: ignore[assignment]
    return cells.replace(
        material=_from_blocks(payload[0], offset),
        temp=_from_blocks(payload[1], offset),
        charge=_from_blocks(payload[2], offset),
        burn=_from_blocks(payload[3], offset),
        age=_from_blocks(payload[4], offset),
    )
