"""Support pass: unsupported solids break or fall (ADR 0012, section 3).

The rules are in `docs/explanation/material-world-physics.md` ("Support and structure"). This module also fixes these
details:

- Support distance is the exact shortest path over solid cells from bearing ground. Hanging below a cell is a
  cost-1 step, and cost-1 steps never run through powder.
- A `break` solid becomes `break_into` with age and burn reset. A `fall` solid drops one cell inside its column.
- The relaxation is exact for catalog spans up to three and fully deterministic.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..cells import Cells, effective_density, interior_mask
from ..chemistry import Chemistry
from ..schema.base import GAS, LIQUID, POWDER, SOLID, UNSUPPORTED_BREAK, UNSUPPORTED_FALL

_INF = 1000


def _vertical_up(dist: jax.Array, is_solid: jax.Array) -> jax.Array:
    """Propagate support distance upward through solid columns via associative scan."""
    pass_through = is_solid.at[:, 0, :].set(False)

    def combine(left, right):
        p1, v1 = left
        p2, v2 = right
        return p1 & p2, jnp.where(p2, jnp.minimum(v1, v2), v2)

    _, out = jax.lax.associative_scan(combine, (pass_through, dist), axis=1)
    return out


def _step_cost1(dist: jax.Array, is_solid: jax.Array) -> jax.Array:
    """Relax support distance one cost-1 step through solid cells.

    The cost-1 neighbours are the horizontal cells `(x+-1, y, z)`
    and `(x, y, z+-1)` and the cell above `(x, y+1, z)`, whose
    downward hanging step onto this cell costs 1. Only solid
    neighbours offer their distance plus one; upward steps are
    handled separately by `_vertical_up` at cost 0.
    """
    pad_dist = jnp.pad(dist, ((1, 1), (0, 1), (1, 1)), constant_values=_INF)
    pad_solid = jnp.pad(is_solid, ((1, 1), (0, 1), (1, 1)), constant_values=False)
    best = jnp.full(dist.shape, _INF, dtype=jnp.int16)
    for dist_view, solid_view in (
        (pad_dist[:-2, :-1, 1:-1], pad_solid[:-2, :-1, 1:-1]),
        (pad_dist[2:, :-1, 1:-1], pad_solid[2:, :-1, 1:-1]),
        (pad_dist[1:-1, :-1, :-2], pad_solid[1:-1, :-1, :-2]),
        (pad_dist[1:-1, :-1, 2:], pad_solid[1:-1, :-1, 2:]),
        (pad_dist[1:-1, 1:, 1:-1], pad_solid[1:-1, 1:, 1:-1]),
    ):
        offer = jnp.where(solid_view, dist_view + 1, jnp.int16(_INF))
        best = jnp.minimum(best, offer)
    return jnp.where(is_solid, jnp.minimum(dist, best), dist)


def _fall_solids(cells: Cells, chem: Chemistry, falls: jax.Array) -> Cells:
    """Drop each falling run one cell by an exact column permutation.

    A maximal contiguous vertical run of `falls` cells drops when
    its bottom cell sits at `y >= 2` over a lighter gas or liquid
    cell. One upward associative scan carries the displaced source
    row `bottom - 1` to every cell of the run. The source row for
    a cell is the cell above it inside a dropping run, the
    displaced row at the run top, and the cell itself elsewhere.
    Distinct runs shift inside disjoint row intervals, so the
    source map is a bijection of each column: every material and
    payload multiset is conserved bit for bit
    (proof: tests/python/proofs/test_support_proofs.py). The material,
    temperature, charge, burn, age and moisture permute; `light`, `odor`,
    and `sound` stay at their grid positions.
    """
    material = cells.material
    state = chem.state[material]
    is_fluid = (state == GAS) | (state == LIQUID)
    eff = effective_density(chem, material, cells.temp)
    size_y = int(material.shape[1])
    index_y = jnp.arange(size_y, dtype=jnp.int32)[None, :, None]
    falls_below = jnp.pad(falls, ((0, 0), (1, 0), (0, 0)), constant_values=False)[:, :-1, :]
    fluid_below = jnp.pad(is_fluid, ((0, 0), (1, 0), (0, 0)), constant_values=False)[:, :-1, :]
    eff_below = jnp.pad(eff, ((0, 0), (1, 0), (0, 0)), constant_values=jnp.inf)[:, :-1, :]
    is_bottom = falls & ~falls_below
    can_drop = is_bottom & (index_y >= 2) & fluid_below & (eff_below < eff)
    pass_through = falls & falls_below
    init_src = jnp.where(can_drop, index_y - 1, jnp.int32(-1))

    def combine(left, right):
        p1, v1 = left
        p2, v2 = right
        return p1 & p2, jnp.where(p2, v1, v2)

    _, displaced = jax.lax.associative_scan(combine, (pass_through, init_src), axis=1)
    drops = falls & (displaced >= 0)
    drops_above = jnp.pad(drops, ((0, 0), (0, 1), (0, 0)), constant_values=False)[:, 1:, :]
    src = jnp.where(drops_above, index_y + 1, jnp.where(drops, displaced, index_y)).astype(jnp.int32)
    return cells.replace(
        material=jnp.take_along_axis(cells.material, src, axis=1),
        temp=jnp.take_along_axis(cells.temp, src, axis=1),
        charge=jnp.take_along_axis(cells.charge, src, axis=1),
        burn=jnp.take_along_axis(cells.burn, src, axis=1),
        age=jnp.take_along_axis(cells.age, src, axis=1),
        moisture=None if cells.moisture is None else jnp.take_along_axis(cells.moisture, src, axis=1),
    )


def _pack_columns(grid: jax.Array) -> jax.Array:
    """Pack a boolean `(X, Y, Z)` grid into uint32 column words on axis 1.

    Bit `y` of word `(x, z)` is row `y`; callers only use this at
    `Y <= 32`, so every row fits in one word and bits at or above
    `Y` stay zero.
    """
    size_y = int(grid.shape[1])
    shifts = jnp.arange(size_y, dtype=jnp.uint32)[None, :, None]
    return jnp.sum(grid.astype(jnp.uint32) << shifts, axis=1, dtype=jnp.uint32)


def _unpack_columns(words: jax.Array, size_y: int) -> jax.Array:
    """Unpack uint32 `(X, Z)` column words into a boolean `(X, Y, Z)` grid."""
    shifts = jnp.arange(size_y, dtype=jnp.uint32)[None, :, None]
    return ((words[:, None, :] >> shifts) & jnp.uint32(1)).astype(bool)


def _run_masks(word: jax.Array, size_y: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Return Kogge-Stone contiguous-run masks `s1, s2, s4` and `s8` for a word.

    Bit `y` of `s1` means rows `y` and `y - 1` are both set, `s2`
    means four consecutive rows ending at `y` are set, `s4` means
    eight, and `s8` means sixteen. `s8` is `None` when `Y <= 16`,
    where a 16-row jump can never be needed.
    """
    s1 = word & (word << jnp.uint32(1))
    s2 = s1 & (s1 << jnp.uint32(2))
    s4 = s2 & (s2 << jnp.uint32(4))
    s8 = s4 & (s4 << jnp.uint32(8)) if size_y > 16 else None
    return s1, s2, s4, s8


def _upward_flood_u32(
    seed: jax.Array,
    s1: jax.Array,
    s2: jax.Array,
    s4: jax.Array,
    s8: jax.Array | None,
    solid_w: jax.Array,
) -> jax.Array:
    """Propagate seed bits upward through contiguous runs of `solid_w`.

    Doubling steps of 1, 2, 4, 8 (and 16 when `s8` is present)
    reach every row of a run from any seed at or below it: the
    step-1 mask is `solid_w` itself, so a powder seed directly
    below a solid run floods it, and each longer step is masked by
    the run mask proving the intervening rows are all set.
    """
    out = seed
    out = out | ((out << jnp.uint32(1)) & solid_w)
    out = out | ((out << jnp.uint32(2)) & s1)
    out = out | ((out << jnp.uint32(4)) & s2)
    out = out | ((out << jnp.uint32(8)) & s4)
    if s8 is not None:
        out = out | ((out << jnp.uint32(16)) & s8)
    return out


def _step_cost1_u32(r: jax.Array, solid_w: jax.Array) -> jax.Array:
    """Add solid cells one cost-1 step from the reachability word `r`.

    Only solid sources offer support, so powder never supports a
    horizontal neighbour or a cell hanging below it. The `>> 1`
    term is the solid above offering its distance plus one to the
    cell below; the other terms are the four horizontal neighbour
    columns, zero padded at the borders.
    """
    src = r & solid_w
    pad_x = jnp.pad(src, ((1, 1), (0, 0)), constant_values=jnp.uint32(0))
    pad_z = jnp.pad(src, ((0, 0), (1, 1)), constant_values=jnp.uint32(0))
    offer = (src >> jnp.uint32(1)) | pad_x[:-2, :] | pad_x[2:, :] | pad_z[:, :-2] | pad_z[:, 2:]
    return r | (offer & solid_w)


def _support_pass_reference(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Break or drop interior solids whose support distance exceeds their span.

    Powder and outer-shell solids start at distance zero. Three
    rounds of one upward scan and one cost-1 relaxation, plus a
    final upward scan, give exact distances for every catalog
    span (at most three). Beyond span, `break` solids become
    their `break_into` material and `fall` solids drop one cell
    intact through lighter gas or liquid.
    """
    del key, phase  # deterministic relaxation needs no randomness or block phase
    material = cells.material
    is_solid = chem.state[material] == SOLID
    is_powder = chem.state[material] == POWDER
    size_x, size_y, size_z = (int(s) for s in material.shape)
    index_x = jnp.arange(size_x)[:, None, None]
    index_z = jnp.arange(size_z)[None, None, :]
    index_y = jnp.arange(size_y)[None, :, None]
    shell = (index_x == 0) | (index_x == size_x - 1) | (index_y == 0) | (index_z == 0) | (index_z == size_z - 1)
    dist = jnp.full(material.shape, _INF, dtype=jnp.int16)
    dist = jnp.where(is_powder | (is_solid & shell), jnp.int16(0), dist)
    for _round in range(3):
        dist = _vertical_up(dist, is_solid)
        dist = _step_cost1(dist, is_solid)
    dist = _vertical_up(dist, is_solid)
    interior = interior_mask(material.shape)
    unsupported_solid = interior & is_solid & (dist > chem.span[material])
    breaks = unsupported_solid & (chem.unsupported[material] == UNSUPPORTED_BREAK) & (chem.break_into[material] >= 0)
    falls = unsupported_solid & (chem.unsupported[material] == UNSUPPORTED_FALL)
    break_target = chem.break_into[material].astype(jnp.uint8)
    new_mat = jnp.where(breaks, break_target, material)
    broken_cells = cells.replace(
        material=new_mat,
        age=jnp.where(breaks, jnp.uint8(0), cells.age),
        burn=jnp.where(breaks, jnp.uint8(0), cells.burn),
        moisture=None if cells.moisture is None else jnp.where(breaks, jnp.uint8(0), cells.moisture),
    )
    return _fall_solids(broken_cells, chem, falls)


def _fall_solids_bitpacked(cells: Cells, chem: Chemistry, falls: jax.Array) -> Cells:
    """Drop each falling run one cell, packed into uint32 column words.

    Bit-for-bit the permutation of `_fall_solids`: a run drops when
    its bottom cell sits at `y >= 2` over a lighter fluid, the
    upward flood marks every cell of a dropping run, and the
    displaced source row (run bottom minus one) comes from the
    highest zero bit of `drops_w` below each cell, which exists
    because a dropping bottom is at `y >= 2`. The material,
    temperature, charge, burn, age and moisture permute.
    """
    material = cells.material
    state = chem.state[material]
    is_fluid = (state == GAS) | (state == LIQUID)
    eff = effective_density(chem, material, cells.temp)
    size_y = int(material.shape[1])
    index_y = jnp.arange(size_y, dtype=jnp.int32)[None, :, None]
    falls_w = _pack_columns(falls)
    is_bottom_w = falls_w & ~(falls_w << jnp.uint32(1))
    fluid_below = jnp.pad(is_fluid, ((0, 0), (1, 0), (0, 0)), constant_values=False)[:, :-1, :]
    eff_below = jnp.pad(eff, ((0, 0), (1, 0), (0, 0)), constant_values=jnp.inf)[:, :-1, :]
    can_drop = _unpack_columns(is_bottom_w, size_y) & (index_y >= 2) & fluid_below & (eff_below < eff)
    can_drop_w = _pack_columns(can_drop)
    f1, f2, f4, f8 = _run_masks(falls_w, size_y)
    drops_w = _upward_flood_u32(can_drop_w, f1, f2, f4, f8, falls_w)
    return _apply_drops(cells, drops_w)


def _apply_drops(cells: Cells, drops_w: jax.Array) -> Cells:
    """Permute the payload of each dropping run and its displaced fluid cell."""
    size_y = int(cells.material.shape[1])
    index_y = jnp.arange(size_y, dtype=jnp.int32)[None, :, None]
    drops = _unpack_columns(drops_w, size_y)
    drops_above = _unpack_columns(drops_w >> jnp.uint32(1), size_y)
    below_mask = ((jnp.uint32(1) << jnp.arange(size_y, dtype=jnp.uint32)) - jnp.uint32(1))[None, :, None]
    displaced = jnp.int32(31) - jax.lax.clz((~drops_w)[:, None, :] & below_mask).astype(jnp.int32)
    src = jnp.where(drops_above, index_y + 1, jnp.where(drops, displaced, index_y)).astype(jnp.int32)
    return cells.replace(
        material=jnp.take_along_axis(cells.material, src, axis=1),
        temp=jnp.take_along_axis(cells.temp, src, axis=1),
        charge=jnp.take_along_axis(cells.charge, src, axis=1),
        burn=jnp.take_along_axis(cells.burn, src, axis=1),
        age=jnp.take_along_axis(cells.age, src, axis=1),
        moisture=None if cells.moisture is None else jnp.take_along_axis(cells.moisture, src, axis=1),
    )


def _support_pass_bitpacked(cells: Cells, chem: Chemistry) -> Cells:
    """Bit-packed support pass for `Y <= 32`, exact against `_support_pass_reference`.

    Seeds are powder cells and shell solids at distance zero:
    side-wall columns are grounded at every row, interior columns
    only at `y == 0`, so the top row is never grounded by the
    shell. Four monotone reachability words `r0..r3` hold the
    cells at distance at most 0..3, mirroring the reference's
    three upward scans and cost-1 relaxations; after those rounds
    every reference distance is at most 3 or still `_INF`, so
    `span >= 3` (below `_INF`) reads `r3` exactly, and
    `span >= _INF` is always supported. The flood and the step
    each have a proof in tests/python/proofs/test_support_proofs.py.
    """
    material = cells.material
    is_solid = chem.state[material] == SOLID
    is_powder = chem.state[material] == POWDER
    size_x, size_y, size_z = (int(s) for s in material.shape)
    solid_w = _pack_columns(is_solid)
    powder_w = _pack_columns(is_powder)
    full_mask = jnp.uint32((1 << size_y) - 1) if size_y < 32 else jnp.uint32(0xFFFFFFFF)
    index_x = jnp.arange(size_x)[:, None]
    index_z = jnp.arange(size_z)[None, :]
    wall = (index_x == 0) | (index_x == size_x - 1) | (index_z == 0) | (index_z == size_z - 1)
    shell_w = jnp.where(wall, full_mask, jnp.uint32(1)).astype(jnp.uint32)
    s1, s2, s4, s8 = _run_masks(solid_w, size_y)
    seed = powder_w | (solid_w & shell_w)
    r0 = _upward_flood_u32(seed, s1, s2, s4, s8, solid_w)
    r1 = _upward_flood_u32(r0 | _step_cost1_u32(r0, solid_w), s1, s2, s4, s8, solid_w)
    r2 = _upward_flood_u32(r1 | _step_cost1_u32(r1, solid_w), s1, s2, s4, s8, solid_w)
    r3 = _upward_flood_u32(r2 | _step_cost1_u32(r2, solid_w), s1, s2, s4, s8, solid_w)
    span = chem.span[material]
    supported = jnp.where(
        span >= _INF,
        True,
        jnp.where(
            span == 0,
            _unpack_columns(r0, size_y),
            jnp.where(
                span == 1,
                _unpack_columns(r1, size_y),
                jnp.where(span == 2, _unpack_columns(r2, size_y), _unpack_columns(r3, size_y)),
            ),
        ),
    )
    interior = interior_mask(material.shape)
    unsupported_solid = interior & is_solid & ~supported
    breaks = unsupported_solid & (chem.unsupported[material] == UNSUPPORTED_BREAK) & (chem.break_into[material] >= 0)
    falls = unsupported_solid & (chem.unsupported[material] == UNSUPPORTED_FALL)
    return _fall_solids_bitpacked(_apply_breaks(cells, chem, breaks), chem, falls)


def _apply_breaks(cells: Cells, chem: Chemistry, breaks: jax.Array) -> Cells:
    """Reset the payload of cells that break before any falls."""
    target = chem.break_into[cells.material].astype(jnp.uint8)
    return cells.replace(
        material=jnp.where(breaks, target, cells.material),
        age=jnp.where(breaks, jnp.uint8(0), cells.age),
        burn=jnp.where(breaks, jnp.uint8(0), cells.burn),
        moisture=None if cells.moisture is None else jnp.where(breaks, jnp.uint8(0), cells.moisture),
    )


def support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Break or drop interior solids whose support distance exceeds their span.

    Dispatches to the bit-packed pass at `Y <= 32` and to the
    preserved reference implementation above that height.
    """
    if int(cells.material.shape[1]) > 32:
        return _support_pass_reference(cells, chem, key, phase)
    return _support_pass_bitpacked(cells, chem)


def _support_flags(cells: Cells, chem: Chemistry) -> jax.Array:
    """Encode the material properties and drop test as one byte per cell for support.cu."""
    solid = chem.state == SOLID
    can_break = solid & (chem.unsupported == UNSUPPORTED_BREAK) & (chem.break_into >= 0) & (chem.span < _INF)
    can_fall = solid & (chem.unsupported == UNSUPPORTED_FALL) & (chem.span < _INF)
    flags = (
        solid.astype(jnp.uint8)
        | ((chem.state == POWDER).astype(jnp.uint8) << 1)
        | (can_break.astype(jnp.uint8) << 2)
        | (can_fall.astype(jnp.uint8) << 3)
        | ((chem.span == 0).astype(jnp.uint8) << 4)
        | ((chem.span == 1).astype(jnp.uint8) << 5)
        | ((chem.span == 2).astype(jnp.uint8) << 6)
    )
    # Keep density comparisons in JAX. The kernel excludes intact solids after it knows which cells broke.
    material = cells.material
    product = jnp.where(can_break[material], chem.break_into[material].astype(jnp.uint8), material)
    fluid = (chem.state[product] == GAS) | (chem.state[product] == LIQUID)
    density = effective_density(chem, product, cells.temp)
    lighter = fluid[:, :-1, :] & (density[:, :-1, :] < density[:, 1:, :])
    below = jnp.pad(lighter, ((0, 0), (1, 0), (0, 0)))
    return flags[material] | (below.astype(jnp.uint8) << 7)


def cuda_support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Compute support and fall masks on CUDA and use the reference permutation for their payloads."""
    nx, ny, nz = cells.material.shape
    if ny > 32:
        return support_pass(cells, chem, key, phase)
    columns = jax.ShapeDtypeStruct((nx, nz), jnp.uint32)
    call = jax.ffi.ffi_call("enn_support", (columns, columns), vmap_method="broadcast_all")
    breaks, drops = call(_support_flags(cells, chem))
    broken = _apply_breaks(cells, chem, _unpack_columns(breaks, ny))
    return _apply_drops(broken, drops)
