"""Support pass: unsupported solids break down (ADR 0012, section 3).

This module is layer 3. A solid cell holds only when connected to
bearing ground within its `span`: powder cells and outer-shell
solids are ground at distance zero. Support distance is the exact
shortest path over solid cells from that ground, where upward
steps cost 0 and horizontal or downward steps (including hanging
below a cell) cost 1, and cost-1 steps never run through powder.
An interior solid whose distance exceeds its span and which has a `break_into`
material becomes that material with age and burn reset; the move
pass then lets any resulting powder fall. The relaxation is exact
for catalog spans up to three and fully deterministic.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry
from ..schema import POWDER, SOLID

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


def support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Break interior solids whose support distance exceeds their span.

    Powder and outer-shell solids start at distance zero. Three
    rounds of one upward scan and one cost-1 relaxation, plus a
    final upward scan, give exact distances for every catalog
    span (at most three); anything farther breaks.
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
    breaks = interior & is_solid & (chem.break_into[material] >= 0) & (dist > chem.span[material])
    broken = chem.break_into[material].astype(jnp.uint8)
    return cells.replace(
        material=jnp.where(breaks, broken, material),
        age=jnp.where(breaks, jnp.uint8(0), cells.age),
        burn=jnp.where(breaks, jnp.uint8(0), cells.burn),
    )
