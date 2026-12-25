"""Move pass: gravity and flow by exchange inside 2x2x2 blocks (ADR 0012).

The rules are in `docs/explanation/material-world-physics.md` ("Pass order and rates"). This module also fixes these
details:

- Corner `idx` packs the inner offsets as `idx = (dx << 2) | (dy << 1) | dz`. The per-block mirror reverses the
  inner x and z axes before the rules and undoes the mirror after them; it sends corner `idx` to `idx ^ 5`.
- A moved mask gives each cell at most one swap per tick.
- Each swap records the original corner of both cells. Only the lower corner density and state affect later support
  checks.
- A gas cell uses the effective density `density * 293.15 / (temp + 273.15)`, with temp clamped to at least -200
  degrees. A gas source also swaps sideways with any gas cell of a different material, whatever the density order.
- A liquid moves sideways only on a shortest path to a drop within `DROP_REACH` cells, so it stops on level ground.
"""

import functools

import jax
import jax.numpy as jnp

from ...cells import (
    FACE_NEIGHBOR_SLICES,
    Cells,
    block_offset,
    block_valid_axes,
    effective_density,
    from_corners,
    to_corners,
)
from ...chemistry import Chemistry
from ...schema.base import GAS, LIQUID, POWDER, SOLID

__all__ = ["DROP_REACH", "idle_move_blocks", "move_pass", "sparse_move_batch"]

_VERTICAL = ((2, 0), (3, 1), (6, 4), (7, 5))
_SIDEWAYS = ((0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3), (4, 5), (6, 7))

# How many cells away a liquid can find a drop. A film wider than this keeps its middle (ADR 0036).
DROP_REACH = 8
_BLOCKED = 255
_LEVEL_FACES = tuple(FACE_NEIGHBOR_SLICES[i] for i in (0, 1, 4, 5))


def _mirror_corners(corners: tuple[jax.Array, ...], bit: jax.Array) -> tuple[jax.Array, ...]:
    """Reverse the inner x and z axes of every block whose bit is set.

    Reversing both axes sends corner `idx` to `idx ^ 5`, so each
    position `i` takes the value at `i ^ 5` where the bit holds
    and keeps its own value elsewhere. Applying it twice restores
    the corners.
    """
    return tuple(jnp.where(bit, corners[i ^ 5], corners[i]) for i in range(8))


def _swap(do: jax.Array, a: int, b: int, moved: list[jax.Array], perm: list[jax.Array]) -> None:
    """Both corners still hold their original matter when eligible (test_cells_move_fields.py)."""
    perm[a] = jnp.where(do, jnp.uint8(b), perm[a])
    perm[b] = jnp.where(do, jnp.uint8(a), perm[b])
    moved[a] = moved[a] | do
    moved[b] = moved[b] | do


def _vertical(
    state: list[jax.Array],
    eff: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
    ok_y: jax.Array,
    powders_only=False,
    gases=False,
) -> None:
    """Rule (a): a denser movable upper cell swaps with the cell below it.

    With `gases` only pairs of two gas cells swap, and without it only the other pairs swap.
    """
    for upper, lower in _VERTICAL:
        do = (
            (state[upper] != SOLID)
            & (state[lower] != SOLID)
            & ~((state[upper] == POWDER) & (state[lower] == POWDER))
            & (eff[lower] < eff[upper])
        )
        if powders_only:
            do = do & ((state[upper] == POWDER) | (state[lower] == POWDER))
        do = do & (((state[upper] == GAS) & (state[lower] == GAS)) == gases) & ~moved[upper] & ~moved[lower] & ok_y
        _swap(do, upper, lower, moved, perm)


def _diagonal(
    state: list[jax.Array],
    eff: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
    ok_x: jax.Array,
    ok_y: jax.Array,
    ok_z: jax.Array,
    slider: int,
) -> None:
    """Rule (b): an unsupported cell of the `slider` state (powder or liquid) slides diagonally down."""
    for upper in (2, 3, 6, 7):
        below = upper ^ 2
        supported = ~((state[below] != SOLID) & (eff[below] < eff[upper]))
        is_source = state[upper] == slider
        dx = (upper >> 2) & 1
        dz = upper & 1
        targets = (((dx ^ 1) << 2) | dz, (dx << 2) | (dz ^ 1), ((dx ^ 1) << 2) | (dz ^ 1))
        gates = (ok_y & ok_x, ok_y & ok_z, ok_y & ok_x & ok_z)
        for target, gate in zip(targets, gates, strict=True):
            do = is_source & supported & ((state[target] == GAS) | (state[target] == LIQUID))
            do = do & (eff[target] < eff[upper]) & ~moved[upper] & ~moved[target] & gate
            _swap(do, upper, target, moved, perm)
            # A later source can stand above this target even though the target cannot move again.
            eff[target] = jnp.where(do, eff[upper], eff[target])
            state[target] = jnp.where(do, state[upper], state[target])


def downhill_weights(cells: Cells, chem: Chemistry) -> jax.Array:
    """Rank the materials once for both downhill implementations."""
    # One byte per cell keeps this search cheap: gases weigh nothing next to a liquid, and solids never give way.
    order = 1 + jnp.sum(chem.density[:, None] > chem.density, axis=1)
    rank = jnp.where(chem.state == GAS, 0, jnp.where(chem.state == SOLID, _BLOCKED, order)).astype(jnp.uint8)
    return rank[cells.material]


def _downhill(cells: Cells, chem: Chemistry, offset: tuple) -> jax.Array:
    """Return where a liquid may leave each cell, for its two partners in the blocks of this offset.

    Bit 1 stands for the partner along x and bit 2 for the partner along z. A bit is set when the partner is the
    first cell of a shortest level path to a drop: every cell on the path, and the cell below its end, is lighter
    than the liquid. Solids block a path. A liquid that can fall straight down gets no bit.
    """
    weight = downhill_weights(cells, chem)
    # The heaviest cell that a liquid must push aside to reach a drop from here, over paths of growing length.
    barrier = jnp.pad(weight, ((0, 0), (1, 0), (0, 0)), constant_values=_BLOCKED)[:, :-1]
    size_x, _, size_z = weight.shape
    lower_x = (jnp.arange(size_x)[:, None, None] - offset[0]) % 2 == 0
    lower_z = (jnp.arange(size_z)[None, None, :] - offset[2]) % 2 == 0
    along_x = along_z = jnp.zeros(weight.shape, bool)
    for _ in range(DROP_REACH):
        entry = jnp.pad(jnp.maximum(weight, barrier), 1, constant_values=_BLOCKED)
        right, left, front, back = (entry[face] for face in _LEVEL_FACES)
        waiting = barrier >= weight
        along_x = along_x | (waiting & (jnp.where(lower_x, right, left) < weight))
        along_z = along_z | (waiting & (jnp.where(lower_z, front, back) < weight))
        barrier = functools.reduce(jnp.minimum, (right, left, front, back), barrier)
    return along_x.astype(jnp.uint8) | (along_z.astype(jnp.uint8) << 1)


def _sideways(
    mat: tuple[jax.Array, ...],
    state: list[jax.Array],
    eff: list[jax.Array],
    spread: list[jax.Array],
    moved: list[jax.Array],
    perm: list[jax.Array],
    draws: jax.Array,
    downhill: tuple[jax.Array, ...] | None,
    ok_x: jax.Array,
    ok_z: jax.Array,
) -> None:
    """Rule (c): a liquid or gas swaps sideways by its spread chance.

    With `downhill` the liquids move, and without it the gases move.

    Each undirected edge gets one try with either end as the source. A liquid source swaps only into a lighter cell
    on its way to a drop (`_downhill`). A gas source swaps with any gas cell of a different material, whatever the
    density order. The source end also needs its own spread draw to pass.
    """

    def leaves(source, target, way):
        if downhill is None:
            may_go = (state[source] == GAS) & (state[target] == GAS) & (mat[target] != mat[source])
        else:
            lighter = eff[target] < eff[source]
            may_go = (state[source] == LIQUID) & lighter & ((downhill[source] & way) != 0)
        return may_go & (draws[source] < spread[source])

    for a, b in _SIDEWAYS:
        way = 1 if (a ^ b) == 4 else 2
        a_ok, b_ok = leaves(a, b, way), leaves(b, a, way)
        gate = ok_x if (a ^ b) == 4 else ok_z
        do = (a_ok | b_ok) & (state[a] != SOLID) & (state[b] != SOLID) & ~moved[a] & ~moved[b] & gate
        _swap(do, a, b, moved, perm)


def _permute_corners(
    mirrored: tuple[jax.Array, ...], mirror_bit: jax.Array, perm_idx: jax.Array, offset: tuple
) -> jax.Array:
    """Return the flat source index at each destination, back in grid order."""
    permuted = jnp.take_along_axis(jnp.stack(mirrored, axis=-1), perm_idx, axis=-1)
    restored = _mirror_corners(tuple(permuted[..., i] for i in range(8)), mirror_bit)
    return from_corners(restored, offset)


def _movement_rules(mat, temp_c, chem, draws, gates, powders_only=False, blocked=None, downhill=None):
    """Share the swap order between full grids and selected mirrored corners.

    The result only swaps cells, and solids stay (proof: tests/python/proofs/test_movement_proofs.py).
    """
    ok_x, ok_y, ok_z = gates
    block_shape = mat[0].shape
    state = [chem.state[c] for c in mat]
    eff = [effective_density(chem, mat[i], temp_c[i]) for i in range(8)]
    spread = [chem.spread_chance[c] for c in mat]
    # Each rule reads registers that earlier rules wrote. The two barriers store those registers once,
    # because XLA CPU otherwise recomputes the whole chain inside every reader.
    state, eff, spread = (list(registers) for registers in jax.lax.optimization_barrier((state, eff, spread)))
    moved = list(blocked) if blocked is not None else [jnp.zeros(block_shape, dtype=bool) for _ in range(8)]
    perm = [jnp.full(block_shape, i, dtype=jnp.uint8) for i in range(8)]
    _vertical(state, eff, moved, perm, ok_y, powders_only)
    if not powders_only:
        _diagonal(state, eff, moved, perm, ok_x, ok_y, ok_z, LIQUID)
        registers = jax.lax.optimization_barrier((state, eff, moved, perm))
        state, eff, moved, perm = (list(register) for register in registers)
        _sideways(mat, state, eff, spread, moved, perm, draws, downhill, ok_x, ok_z)
        # Warm air rises on every tick and holds back what is beside it. The liquids go first, so that a wall of
        # water falls. The powders go later, so that heaps slide no more often than they need to (ADR 0036).
        _vertical(state, eff, moved, perm, ok_y, gases=True)
    _diagonal(state, eff, moved, perm, ok_x, ok_y, ok_z, POWDER)
    if not powders_only:
        _sideways(mat, state, eff, spread, moved, perm, draws, None, ok_x, ok_z)
    return jnp.stack(perm, axis=-1)


def movement_draws(key, block_shape):
    """Keep both movement backends on the same random stream."""
    mirror_key, sideways_key = jax.random.split(key, 2)
    mirror_bit = jax.random.uniform(mirror_key, block_shape) < 0.5
    return mirror_bit, jax.random.uniform(sideways_key, (8, *block_shape))


def move_pass(
    cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array, *, powders_only=False, blocked=None
) -> Cells:
    """Return new cells with payload cells exchanged by gravity and flow rules.

    The key is split into a mirror key and a sideways draw key. The phase may be a Python int or a traced int32
    scalar. The material, temperature, charge, burn, age and moisture move together. Site fields stay in place.
    See test_cuda_move.py for the shifted block boundaries and payload replay.
    """
    offset = block_offset(phase)
    ok_x, ok_y, ok_z = block_valid_axes(cells.material.shape, offset)
    block_shape = tuple(int(size) // 2 for size in cells.material.shape)
    mirror_bit, draws = movement_draws(key, block_shape)
    indices = jnp.arange(cells.material.size, dtype=jnp.int32).reshape(cells.material.shape)
    mirrored = _mirror_corners(to_corners(indices, offset), mirror_bit)

    def corners(field):
        flat = field.ravel()
        return tuple(flat[i] for i in mirrored)

    mat = corners(cells.material)
    temp_c = corners(cells.temp)
    if blocked is not None:
        blocked = corners(blocked)
    downhill = None if powders_only else corners(_downhill(cells, chem, offset))
    perm_idx = _movement_rules(mat, temp_c, chem, draws, (ok_x, ok_y, ok_z), powders_only, blocked, downhill)
    sources = _permute_corners(mirrored, mirror_bit, perm_idx, offset)

    return exchange_payload(cells, sources)


def exchange_payload(cells: Cells, sources: jax.Array) -> Cells:
    """Transport material and payload while leaving the site fields in place."""

    def exchange(field):
        return field.ravel()[sources]

    return cells.replace(
        material=exchange(cells.material),
        temp=exchange(cells.temp),
        charge=exchange(cells.charge),
        burn=exchange(cells.burn),
        age=exchange(cells.age),
        moisture=None if cells.moisture is None else exchange(cells.moisture),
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

    mirrors, sideways = jax.vmap(lambda key: movement_draws(key, shape))(keys)
    return mirrors.ravel()[ids], jnp.moveaxis(sideways, 1, 0).reshape(8, -1)[:, ids]


def _move_selected(cells, chem, keys, phase, active, capacity):
    """Compute one permutation per selected block and apply it to the original payloads."""
    ids = jnp.flatnonzero(active, size=capacity, fill_value=active.size)
    # Read padding from a valid block, then discard its writes (test_sparse_move.py).
    safe = jnp.minimum(ids, active.size - 1)
    offset = block_offset(phase)
    indices, gates = _block_cells(safe, cells.material.shape[1:], offset)
    mirror, draws = _selected_draws(keys, active.shape[1:], safe)
    flip = jnp.where(mirror, 5, 0)
    mirrored = jnp.take_along_axis(indices, jnp.arange(8)[:, None] ^ flip, axis=0)
    mat = tuple(cells.material.ravel()[mirrored])
    temp = cells.temp.ravel()[mirrored]
    downhill = jax.vmap(lambda world: _downhill(world, chem, offset))(cells).ravel()[mirrored]
    permutation = _movement_rules(mat, temp, chem, draws, gates, downhill=downhill)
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
        moisture=None if cells.moisture is None else exchange(cells.moisture),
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
