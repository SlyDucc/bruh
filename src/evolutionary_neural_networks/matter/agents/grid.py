"""Cell-coordinate helpers shared by the move and interact resolvers: bounds, safe gathers, and body occupancy."""

import jax
import jax.numpy as jnp

from ..cells import Cells
from .bodies import Bodies


def _inside(x: jax.Array, y: jax.Array, z: jax.Array, shape: tuple[int, int, int]) -> jax.Array:
    """Return where a cell is strictly inside the outer shell."""
    return (x >= 1) & (x <= shape[0] - 2) & (y >= 1) & (y <= shape[1] - 2) & (z >= 1) & (z <= shape[2] - 2)


def _clip3(cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Clip cell coordinates into the grid for safe gathers and writes."""
    shape = cells.material.shape
    return jnp.clip(x, 0, shape[0] - 1), jnp.clip(y, 0, shape[1] - 1), jnp.clip(z, 0, shape[2] - 1)


def _mat_at(cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array) -> jax.Array:
    """Gather the material id at clipped cell coordinates."""
    cx, cy, cz = _clip3(cells, x, y, z)
    return cells.material[cx, cy, cz]


def _occupied_by_other(bodies: Bodies, tx: jax.Array, ty: jax.Array, tz: jax.Array, self_i: jax.Array) -> jax.Array:
    """Return where a living body other than `self_i` is at the target."""
    same = jnp.all(bodies.pos == jnp.stack([tx, ty, tz], axis=-1)[..., None, :], axis=-1)
    idx = jnp.arange(int(bodies.pos.shape[0]))
    return jnp.any(bodies.alive & same & (idx != self_i[..., None]), axis=-1)
