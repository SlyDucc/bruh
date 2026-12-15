"""Move pass: gravity and flow by exchange inside 2x2x2 blocks (ADR 0012).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. Every rule reads only the
`state`, effective `density`, and `spread_chance` registers, plus
the per-cell temperature for gas density.

The grid is split into 8 corner registers per field, one
`(BX, BY, BZ)` array per corner of the 2x2x2 blocks, by the shared
helpers in `cells`. Corner `idx` packs the inner offsets as
`idx = (dx << 2) | (dy << 1) | dz`. A seeded bit per block mirrors
the inner x and z axes before the rules and undoes the mirror
after the rules; reversing both axes sends corner `idx` to
`idx ^ 5`. Rules then run in a fixed static order: vertical
swaps, diagonal slides, then sideways swaps. A moved mask gives
each cell at most one swap per tick.

Only the kinematic registers `material`, `state`, effective
density, and spread chance take part in the rule swaps, together
with the moved mask and a permutation register that records where
each cell started. The payload fields `temp`, `charge`, `burn`,
and `age` are permuted once at the end by that register, so their
values travel with their matter. `light`, `odor`, and `sound` are
fields of space and stay at their positions.

Gas density depends on temperature: a gas cell uses the effective
density `density * 293.15 / (temp + 273.15)` with temp clamped to
at least -200 degrees. Other states use density as is. So hot gas
rises and cold gas sinks. A gas source also swaps sideways with
any gas cell of a different material, whatever the density order.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells, block_offset, block_valid_axes, effective_density, from_corners, to_corners
from ..chemistry import Chemistry
from ..schema.base import GAS, LIQUID, POWDER, SOLID

_VERTICAL = ((2, 0), (3, 1), (6, 4), (7, 5))
_SIDEWAYS = ((0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3), (4, 5), (6, 7))


def _mirror_corners(corners: tuple[jax.Array, ...], bit: jax.Array) -> tuple[jax.Array, ...]:
    """Reverse the inner x and z axes of every block whose bit is set.

    Reversing both axes sends corner `idx` to `idx ^ 5`, so each
    position `i` takes the value at `i ^ 5` where the bit holds
    and keeps its own value elsewhere. Applying it twice restores
    the corners.
    """
    widened = bit[..., None] if corners[0].ndim > 3 else bit
    return tuple(jnp.where(widened, corners[i ^ 5], corners[i]) for i in range(8))


def _swap(
    do: jax.Array,
    a: int,
    b: int,
    mat: list[jax.Array],
    state: list[jax.Array],
    eff: list[jax.Array],
    spread: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
) -> None:
    """Exchange corners `a` and `b` of every register list where `do` holds.

    The moved mask is set at both corners where the swap happens.
    The payload fields never take part; they follow the
    permutation register at the end of the pass.
    """
    mat[a], mat[b] = jnp.where(do, mat[b], mat[a]), jnp.where(do, mat[a], mat[b])
    state[a], state[b] = jnp.where(do, state[b], state[a]), jnp.where(do, state[a], state[b])
    eff[a], eff[b] = jnp.where(do, eff[b], eff[a]), jnp.where(do, eff[a], eff[b])
    spread[a], spread[b] = jnp.where(do, spread[b], spread[a]), jnp.where(do, spread[a], spread[b])
    perm[a], perm[b] = jnp.where(do, perm[b], perm[a]), jnp.where(do, perm[a], perm[b])
    moved[a] = jnp.where(do, True, moved[a])
    moved[b] = jnp.where(do, True, moved[b])


def _vertical(
    mat: list[jax.Array],
    state: list[jax.Array],
    eff: list[jax.Array],
    spread: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
    ok_y: jax.Array,
    powders_only=False,
) -> None:
    """Rule (a): a denser movable upper cell swaps with the cell below it."""
    for upper, lower in _VERTICAL:
        do = (
            (state[upper] != SOLID)
            & (state[lower] != SOLID)
            & ~((state[upper] == POWDER) & (state[lower] == POWDER))
            & (eff[lower] < eff[upper])
        )
        if powders_only:
            do = do & ((state[upper] == POWDER) | (state[lower] == POWDER))
        do = do & ~moved[upper] & ~moved[lower] & ok_y
        _swap(do, upper, lower, mat, state, eff, spread, moved, perm)


def _diagonal(
    mat: list[jax.Array],
    state: list[jax.Array],
    eff: list[jax.Array],
    spread: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
    ok_x: jax.Array,
    ok_y: jax.Array,
    ok_z: jax.Array,
    powders_only=False,
) -> None:
    """Rule (b): an unsupported powder or liquid slides diagonally down."""
    for upper in (2, 3, 6, 7):
        below = upper ^ 2
        supported = ~((state[below] != SOLID) & (eff[below] < eff[upper]))
        is_source = (state[upper] == POWDER) | (state[upper] == LIQUID)
        if powders_only:
            is_source = state[upper] == POWDER
        dx = (upper >> 2) & 1
        dz = upper & 1
        targets = (((dx ^ 1) << 2) | dz, (dx << 2) | (dz ^ 1), ((dx ^ 1) << 2) | (dz ^ 1))
        gates = (ok_y & ok_x, ok_y & ok_z, ok_y & ok_x & ok_z)
        for target, gate in zip(targets, gates, strict=True):
            do = is_source & supported & (state[upper] != SOLID) & ((state[target] == GAS) | (state[target] == LIQUID))
            do = do & (eff[target] < eff[upper]) & ~moved[upper] & ~moved[target] & gate
            _swap(do, upper, target, mat, state, eff, spread, moved, perm)


def _sideways(
    mat: list[jax.Array],
    state: list[jax.Array],
    eff: list[jax.Array],
    spread: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
    draws: jax.Array,
    ok_x: jax.Array,
    ok_z: jax.Array,
) -> None:
    """Rule (c): a liquid or gas swaps sideways by its spread chance.

    Each undirected edge gets one try with either end as the
    source. A liquid source swaps only into a lighter cell. A gas
    source swaps with any gas cell of a different material,
    whatever the density order. The source end also needs its own
    spread draw to pass.
    """
    for a, b in _SIDEWAYS:
        a_ok = (
            ((state[a] == LIQUID) & (eff[b] < eff[a])) | ((state[a] == GAS) & (state[b] == GAS) & (mat[b] != mat[a]))
        ) & (draws[a] < spread[a])
        b_ok = (
            ((state[b] == LIQUID) & (eff[a] < eff[b])) | ((state[b] == GAS) & (state[a] == GAS) & (mat[a] != mat[b]))
        ) & (draws[b] < spread[b])
        gate = ok_x if (a ^ b) == 4 else ok_z
        do = (a_ok | b_ok) & (state[a] != SOLID) & (state[b] != SOLID) & ~moved[a] & ~moved[b] & gate
        _swap(do, a, b, mat, state, eff, spread, moved, perm)


def _permute_corners(
    mirrored: tuple[jax.Array, ...], mirror_bit: jax.Array, perm_idx: jax.Array, offset: tuple
) -> jax.Array:
    """Permute already-mirrored corners by the permutation register.

    Gathers, per position, the corner whose matter ended there,
    un-mirrors back to world block coordinates, and joins. Corners
    may carry a trailing channel axis, permuted together.
    """
    stacked = jnp.stack(mirrored, axis=-1)
    if stacked.ndim == 4:
        permuted = jnp.take_along_axis(stacked, perm_idx, axis=-1)
    else:
        idx = jnp.broadcast_to(perm_idx[:, :, :, None, :], stacked.shape)
        permuted = jnp.take_along_axis(stacked, idx, axis=-1)
    restored = _mirror_corners(tuple(permuted[..., i] for i in range(8)), mirror_bit)
    return from_corners(restored, offset)


def _movement_rules(mat, temp_c, chem, draws, gates, powders_only=False, blocked=None):
    """Share the swap order between full grids and selected mirrored corners."""
    ok_x, ok_y, ok_z = gates
    block_shape = mat[0].shape
    state = [chem.state[c] for c in mat]
    eff = [effective_density(chem, mat[i], temp_c[i]) for i in range(8)]
    spread = [chem.spread_chance[c] for c in mat]
    moved = list(blocked) if blocked is not None else [jnp.zeros(block_shape, dtype=bool) for _ in range(8)]
    perm = [jnp.full(block_shape, i, dtype=jnp.uint8) for i in range(8)]
    _vertical(mat, state, eff, spread, moved, perm, ok_y, powders_only)
    _diagonal(mat, state, eff, spread, moved, perm, ok_x, ok_y, ok_z, powders_only)
    if not powders_only:
        _sideways(mat, state, eff, spread, moved, perm, draws, ok_x, ok_z)
    return mat, jnp.stack(perm, axis=-1)


def move_pass(
    cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array, *, powders_only=False, blocked=None
) -> Cells:
    """Return new cells with payload cells exchanged by gravity and flow rules.

    The key is split into a mirror key and a sideways draw key.
    The phase may be a Python int or a traced int32 scalar; the
    block offset rolls with static shifts guarded by the offset
    bits. `material`, `temp`, `charge`, `burn`, and `age` move
    together. `light`, `odor`, and `sound` stay.

    Swaps that would cross a toroidal wrap edge are gated off by
    the `block_valid_axes` masks. Only `material`, `temp`, and one packed
    `(charge, burn, age)` array take the corner pipeline. The `state`, effective density,
    and spread registers are read off the mirrored material (and
    temp) corners directly, and the payload permute reuses the
    already-cornered temp corners.
    """
    offset = block_offset(phase)
    ok_x, ok_y, ok_z = block_valid_axes(cells.material.shape, offset)
    block_shape = tuple(int(size) // 2 for size in cells.material.shape)
    mirror_key, sideways_key = jax.random.split(key, 2)
    mirror_bit = jax.random.uniform(mirror_key, block_shape) < 0.5
    mat = list(_mirror_corners(to_corners(cells.material, offset), mirror_bit))
    temp_c = _mirror_corners(to_corners(cells.temp, offset), mirror_bit)
    draws = jax.random.uniform(sideways_key, (8, *block_shape))
    if blocked is not None:
        blocked = _mirror_corners(to_corners(blocked, offset), mirror_bit)
    mat, perm_idx = _movement_rules(mat, temp_c, chem, draws, (ok_x, ok_y, ok_z), powders_only, blocked)
    material = from_corners(_mirror_corners(tuple(mat), mirror_bit), offset)
    temp = _permute_corners(temp_c, mirror_bit, perm_idx, offset)
    packed = jnp.stack([cells.charge.view(jnp.uint8), cells.burn, cells.age], axis=-1)
    packed_c = _mirror_corners(to_corners(packed, offset), mirror_bit)
    permuted = _permute_corners(packed_c, mirror_bit, perm_idx, offset)
    return cells.replace(
        material=material,
        temp=temp,
        charge=permuted[..., 0].view(jnp.int8),
        burn=permuted[..., 1],
        age=permuted[..., 2],
    )


def idle_move_blocks(cells: Cells, chem: Chemistry, phase: int | jax.Array) -> jax.Array:
    """Prove a subset of blocks idle for this offset only (test_move_activity.py).

    Solids cannot exchange. If every other corner has the same material and
    effective density, neither gravity nor spreading can initiate a swap.
    Equal gas temperatures are sufficient to rule out buoyancy. Other
    materials do not use temperature for movement.
    """
    offset = block_offset(phase)
    material = jnp.stack(to_corners(cells.material, offset))
    mobile = chem.state[material] != SOLID
    first = jnp.max(jnp.where(mobile, material, 0), axis=0)
    same = jnp.all(~mobile | (material == first), axis=0)
    temp = jnp.stack(to_corners(cells.temp, offset))
    low = jnp.min(jnp.where(mobile, temp, jnp.inf), axis=0)
    high = jnp.max(jnp.where(mobile, temp, -jnp.inf), axis=0)
    return same & ((chem.state[first] != GAS) | (low == high) | ~jnp.any(mobile, axis=0))


def _block_cells(ids, shape, offset):
    """Map batch-wide block IDs to flat cell indices and preserve shell gates."""
    nx, ny, nz = shape
    world, local = jnp.divmod(ids, nx * ny * nz // 8)
    xy, z = jnp.divmod(local, nz // 2)
    x, y = jnp.divmod(xy, ny // 2)
    starts = tuple(2 * b + o for b, o in zip((x, y, z), offset, strict=True))
    gates = tuple(start < size - 1 for start, size in zip(starts, shape, strict=True))
    corners = jnp.arange(8)[:, None]
    i = (starts[0] + (corners >> 2)) % nx
    j = (starts[1] + ((corners >> 1) & 1)) % ny
    k = (starts[2] + (corners & 1)) % nz
    return ((world * nx + i) * ny + j) * nz + k, gates


def _selected_draws(keys, shape, ids):
    """Retain the reference random streams at each original world and block."""

    def draws(key):
        mirror_key, sideways_key = jax.random.split(key)
        return jax.random.uniform(mirror_key, shape) < 0.5, jax.random.uniform(sideways_key, (8, *shape))

    mirrors, sideways = jax.vmap(draws)(keys)
    return mirrors.ravel()[ids], jnp.moveaxis(sideways, 1, 0).reshape(8, -1)[:, ids]


def _move_selected(cells, chem, keys, phase, active, capacity):
    """Compute one permutation per selected block and apply it to the original payloads."""
    ids = jnp.flatnonzero(active, size=capacity, fill_value=active.size)
    # Read padding from a valid block, then discard its writes (test_sparse_move.py).
    safe = jnp.minimum(ids, active.size - 1)
    indices, gates = _block_cells(safe, cells.material.shape[1:], block_offset(phase))
    mirror, draws = _selected_draws(keys, active.shape[1:], safe)
    flip = jnp.where(mirror, 5, 0)
    mirrored = jnp.take_along_axis(indices, jnp.arange(8)[:, None] ^ flip, axis=0)
    mat = list(cells.material.ravel()[mirrored])
    temp = cells.temp.ravel()[mirrored]
    _, permutation = _movement_rules(mat, temp, chem, draws, gates)
    sources = jnp.take_along_axis(mirrored, permutation.T, axis=0)
    targets = jnp.where(ids < active.size, mirrored, cells.material.size)

    def exchange(field):
        flat = field.ravel()
        return flat.at[targets].set(flat[sources], mode="drop").reshape(field.shape)

    return cells.replace(
        material=exchange(cells.material),
        temp=exchange(cells.temp),
        charge=exchange(cells.charge),
        burn=exchange(cells.burn),
        age=exchange(cells.age),
    )


def sparse_move_batch(cells: Cells, chem: Chemistry, keys: jax.Array, phase, capacity: int, *, skip_idle=False):
    """Prototype a fixed-capacity movement pass for a batch of worlds.

    Close over capacity and skip_idle under jit. The flag reports full-grid fallback on overflow
    or differing phases (test_sparse_move.py). The optional idle check bypasses padded work.
    """
    if capacity < 1:
        raise ValueError("capacity must be positive")
    phases = jnp.broadcast_to(phase, (cells.material.shape[0],))
    phase = phases[0]
    active = ~jax.vmap(idle_move_blocks, in_axes=(0, None, None))(cells, chem, phase)
    count = active.sum()
    fallback = (count > capacity) | jnp.any(phases != phase)

    def selected():
        return _move_selected(cells, chem, keys, phase, active, capacity)

    def check_idle():
        return jax.lax.cond(count == 0, lambda: cells, selected)

    result = jax.lax.cond(
        fallback,
        lambda: jax.vmap(move_pass, in_axes=(0, None, 0, 0))(cells, chem, keys, phases),
        check_idle if skip_idle else selected,
    )
    return result, fallback
