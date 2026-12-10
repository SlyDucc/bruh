"""Move pass: gravity and flow by exchange inside 2x2x2 blocks (ADR 0012, sections 3 and 4).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
`state`, `density`, and `spread_chance` arrays of the chemistry.

The grid is rolled by the negative block offset, reshaped into
blocks with axes `(BX, BY, BZ, dx, dy, dz)`, and rolled back at the
end. A seeded bit per block mirrors the inner x and z axes before
the rules and undoes the mirror after the rules. Rules then run in
a fixed static order: vertical swaps, diagonal slides, then
sideways swaps. A moved mask gives each cell at most one swap per
tick. Movement only exchanges materials, so each material count
stays exact. Only the material field changes. Every other field
keeps its position, so temperature and the other per-cell fields
stay at their cells when two materials exchange.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells, block_offset
from ..chemistry import Chemistry
from ..schema import GAS, LIQUID, POWDER, SOLID

Pos = tuple[int, int, int]


def _to_blocks(material: jax.Array, offset: tuple[int, int, int]) -> jax.Array:
    """Roll by the negative offset and reshape into blocks for a grid array."""
    rolled = jnp.roll(material, shift=tuple(-value for value in offset), axis=(0, 1, 2))
    size_x, size_y, size_z = (int(size) for size in material.shape)
    blocked = rolled.reshape(size_x // 2, 2, size_y // 2, 2, size_z // 2, 2)
    return blocked.transpose(0, 2, 4, 1, 3, 5)


def _from_blocks(blocks: jax.Array, offset: tuple[int, int, int]) -> jax.Array:
    """Undo the block reshape and roll back by the positive offset."""
    unblocked = blocks.transpose(0, 3, 1, 4, 2, 5)
    flat = unblocked.reshape(int(blocks.shape[0]) * 2, int(blocks.shape[1]) * 2, int(blocks.shape[2]) * 2)
    return jnp.roll(flat, shift=offset, axis=(0, 1, 2))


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


def _swap(blocks: jax.Array, moved: jax.Array, src: Pos, dst: Pos, do: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exchange the materials at two inner positions where `do` holds."""
    src_mat = _cell(blocks, src)
    dst_mat = _cell(blocks, dst)
    blocks = blocks.at[:, :, :, src[0], src[1], src[2]].set(jnp.where(do, dst_mat, src_mat))
    blocks = blocks.at[:, :, :, dst[0], dst[1], dst[2]].set(jnp.where(do, src_mat, dst_mat))
    moved = moved.at[:, :, :, src[0], src[1], src[2]].set(jnp.where(do, True, _cell(moved, src)))
    moved = moved.at[:, :, :, dst[0], dst[1], dst[2]].set(jnp.where(do, True, _cell(moved, dst)))
    return blocks, moved


def _pair_do(blocks: jax.Array, moved: jax.Array, chem: Chemistry, src: Pos, dst: Pos, extra: jax.Array) -> jax.Array:
    """Return the swap condition for one ordered pair of inner positions."""
    src_mat = _cell(blocks, src)
    dst_mat = _cell(blocks, dst)
    return (
        extra
        & _movable(chem, src_mat)
        & _movable(chem, dst_mat)
        & (chem.density[dst_mat] < chem.density[src_mat])
        & ~_cell(moved, src)
        & ~_cell(moved, dst)
    )


def _vertical(blocks: jax.Array, moved: jax.Array, chem: Chemistry) -> tuple[jax.Array, jax.Array]:
    """Rule (a): a denser movable upper cell swaps with the cell below it."""
    for dx in (0, 1):
        for dz in (0, 1):
            do = _pair_do(blocks, moved, chem, (dx, 1, dz), (dx, 0, dz), jnp.ones(blocks.shape[:3], dtype=bool))
            blocks, moved = _swap(blocks, moved, (dx, 1, dz), (dx, 0, dz), do)
    return blocks, moved


def _diagonal(blocks: jax.Array, moved: jax.Array, chem: Chemistry) -> tuple[jax.Array, jax.Array]:
    """Rule (b): an unsupported powder or liquid slides diagonally down."""
    for dx in (0, 1):
        for dz in (0, 1):
            for dst in ((dx ^ 1, 0, dz), (dx, 0, dz ^ 1), (dx ^ 1, 0, dz ^ 1)):
                blocks, moved = _diagonal_try(blocks, moved, chem, (dx, 1, dz), dst)
    return blocks, moved


def _diagonal_try(
    blocks: jax.Array, moved: jax.Array, chem: Chemistry, src: Pos, dst: Pos
) -> tuple[jax.Array, jax.Array]:
    """Try one diagonal slide for every block and return the new block state."""
    src_mat = _cell(blocks, src)
    below_mat = _cell(blocks, (src[0], 0, src[2]))
    state = chem.state[src_mat]
    is_source = (state == POWDER) | (state == LIQUID)
    lighter_below = _movable(chem, below_mat) & (chem.density[below_mat] < chem.density[src_mat])
    supported = ~lighter_below
    do = _pair_do(blocks, moved, chem, src, dst, is_source & supported)
    return _swap(blocks, moved, src, dst, do)


def _sideways(blocks: jax.Array, moved: jax.Array, chem: Chemistry, draws: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Rule (c): a liquid or gas swaps sideways by its spread chance."""
    for dy in (0, 1):
        for dx in (0, 1):
            for dz in (0, 1):
                blocks, moved = _sideways_try(blocks, moved, chem, draws, (dx, dy, dz), (dx ^ 1, dy, dz))
                blocks, moved = _sideways_try(blocks, moved, chem, draws, (dx, dy, dz), (dx, dy, dz ^ 1))
    return blocks, moved


def _sideways_try(
    blocks: jax.Array, moved: jax.Array, chem: Chemistry, draws: jax.Array, src: Pos, dst: Pos
) -> tuple[jax.Array, jax.Array]:
    """Try one sideways swap for every block and return the new block state."""
    src_mat = _cell(blocks, src)
    state = chem.state[src_mat]
    is_source = (state == LIQUID) | (state == GAS)
    draw = draws[:, :, :, src[0], src[1], src[2]]
    extra = is_source & (draw < chem.spread_chance[src_mat])
    do = _pair_do(blocks, moved, chem, src, dst, extra)
    return _swap(blocks, moved, src, dst, do)


def move_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with materials exchanged by gravity and flow rules.

    The key is split into a mirror key and a sideways draw key. One
    sideways draw array covers every inner position, and one draw
    per source cell guards both sideways partner tries. Only the
    material field changes. Every other field stays at its position.
    """
    offset = block_offset(phase)
    blocks = _to_blocks(cells.material, offset)
    mirror_key, sideways_key = jax.random.split(key, 2)
    mirror_bit = jax.random.uniform(mirror_key, blocks.shape[:3]) < 0.5
    blocks = _mirror(blocks, mirror_bit)
    moved = jnp.zeros(blocks.shape, dtype=bool)
    blocks, moved = _vertical(blocks, moved, chem)
    blocks, moved = _diagonal(blocks, moved, chem)
    draws = jax.random.uniform(sideways_key, blocks.shape)
    blocks, moved = _sideways(blocks, moved, chem, draws)
    blocks = _mirror(blocks, mirror_bit)
    return cells.replace(material=_from_blocks(blocks, offset))
