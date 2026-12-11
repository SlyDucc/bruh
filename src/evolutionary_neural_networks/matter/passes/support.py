"""Support pass: unsupported solids break or fall (ADR 0012, section 3).

This module is layer 3. A solid cell holds only when connected to
bearing ground within its `span`: powder cells and outer-shell
solids are ground at distance zero. Support distance is the exact
shortest path over solid cells from that ground, where upward
steps cost 0 and horizontal or downward steps (including hanging
below a cell) cost 1, and cost-1 steps never run through powder.
An interior solid whose distance exceeds its span follows its
catalog `unsupported` policy: a `break` solid with a `break_into`
material becomes that material with age and burn reset, while a
`fall` solid drops one cell intact inside its column. The
relaxation is exact for catalog spans up to three and fully
deterministic.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry
from ..schema import GAS, LIQUID, POWDER, SOLID, UNSUPPORTED_BREAK, UNSUPPORTED_FALL

_INF = 1000
_REF_TEMP_K = 293.15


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


def _eff_density(chem: Chemistry, material: jax.Array, temp: jax.Array) -> jax.Array:
    """Return the effective density of cells from material and temperature.

    Gas cells scale density by `293.15 / (temp + 273.15)` with temp
    clamped to at least -200 degrees, matching the move pass.
    Other states use density as is.
    """
    temp_f32 = temp.astype(jnp.float32)
    factor = _REF_TEMP_K / (jnp.maximum(temp_f32, -200.0) + 273.15)
    return jnp.where(chem.state[material] == GAS, chem.density[material] * factor, chem.density[material])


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
    payload multiset is conserved bit for bit. Only `material`,
    `temp`, `charge`, `burn`, and `age` permute; `light`, `odor`,
    and `sound` stay at their grid positions.
    """
    material = cells.material
    state = chem.state[material]
    is_fluid = (state == GAS) | (state == LIQUID)
    eff = _eff_density(chem, material, cells.temp)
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
    )


def support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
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
    interior = jnp.zeros(material.shape, dtype=bool).at[1:-1, 1:-1, 1:-1].set(True)
    unsupported_solid = interior & is_solid & (dist > chem.span[material])
    breaks = unsupported_solid & (chem.unsupported[material] == UNSUPPORTED_BREAK) & (chem.break_into[material] >= 0)
    falls = unsupported_solid & (chem.unsupported[material] == UNSUPPORTED_FALL)
    break_target = chem.break_into[material].astype(jnp.uint8)
    broken_cells = cells.replace(
        material=jnp.where(breaks, break_target, material),
        age=jnp.where(breaks, jnp.uint8(0), cells.age),
        burn=jnp.where(breaks, jnp.uint8(0), cells.burn),
    )
    return _fall_solids(broken_cells, chem, falls)
