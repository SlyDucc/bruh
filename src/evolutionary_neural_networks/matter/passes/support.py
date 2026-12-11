"""Support pass: unsupported solids break down (ADR 0012, section 3).

This module is layer 3. A solid cell holds only when connected to
bearing ground within its `span`: powder cells and outer-shell
solids are ground at distance zero. Support distance relaxes
upward through solid pillars and sideways through solid
cantilevers, never horizontally through powder. An interior solid
whose distance exceeds its span and which has a `break_into`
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
    """Propagate support distance upward through solid columns."""
    height = int(dist.shape[1])

    def body(carry, y):
        current, prev_row = carry
        row = jnp.where(is_solid[:, y, :], jnp.minimum(current[:, y, :], prev_row), current[:, y, :])
        current = current.at[:, y, :].set(row)
        return (current, row), None

    init = (dist, dist[:, 0, :])
    (out, _last), _ = jax.lax.scan(body, init, jnp.arange(1, height, dtype=jnp.int32), unroll=1)
    return out


def _horizontal(dist: jax.Array, is_solid: jax.Array) -> jax.Array:
    """Relax support distance one step sideways through solid cells."""
    pad_dist = jnp.pad(dist, ((1, 1), (0, 0), (1, 1)), constant_values=_INF)
    pad_solid = jnp.pad(is_solid, ((1, 1), (0, 0), (1, 1)), constant_values=False)
    best = jnp.full(dist.shape, _INF, dtype=jnp.int32)
    for dist_view, solid_view in (
        (pad_dist[:-2, :, 1:-1], pad_solid[:-2, :, 1:-1]),
        (pad_dist[2:, :, 1:-1], pad_solid[2:, :, 1:-1]),
        (pad_dist[1:-1, :, :-2], pad_solid[1:-1, :, :-2]),
        (pad_dist[1:-1, :, 2:], pad_solid[1:-1, :, 2:]),
    ):
        offer = jnp.where(solid_view, dist_view + 1, jnp.int32(_INF))
        best = jnp.minimum(best, offer)
    return jnp.where(is_solid, jnp.minimum(dist, best), dist)


def support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Break interior solids whose support distance exceeds their span.

    Powder and outer-shell solids start at distance zero. Two
    rounds of one upward scan and two horizontal relaxations cover
    every catalog span (at most three); anything farther breaks.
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
    dist = jnp.full(material.shape, _INF, dtype=jnp.int32)
    dist = jnp.where(is_powder | (is_solid & shell), jnp.int32(0), dist)
    for _round in range(2):
        dist = _vertical_up(dist, is_solid)
        dist = _horizontal(dist, is_solid)
        dist = _horizontal(dist, is_solid)
    dist = _vertical_up(dist, is_solid)
    interior = jnp.zeros(material.shape, dtype=bool).at[1:-1, 1:-1, 1:-1].set(True)
    breaks = interior & is_solid & (chem.break_into[material] >= 0) & (dist > chem.span[material])
    broken = chem.break_into[material].astype(jnp.uint8)
    return cells.replace(
        material=jnp.where(breaks, broken, material),
        age=jnp.where(breaks, jnp.uint8(0), cells.age),
        burn=jnp.where(breaks, jnp.uint8(0), cells.burn),
    )
