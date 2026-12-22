"""Light falling down each column of the grid (ADR 0012, section 5).

The top shell row and the top interior row both store 1.0. The shell transparency never enters the product, so a
solid shell does not darken the row below it.
"""

import jax
import jax.numpy as jnp

from ...chemistry import Chemistry


def column_light(material: jax.Array, chem: Chemistry) -> jax.Array:
    """Return light per cell, with sky entering at the top interior row.

    The top shell row and the top interior row both have light 1.0.
    Each row below multiplies the light of the row above by the
    transparency of that row above. The product runs over interior
    rows only, as a reversed cumulative product with transparency
    shifted by one row, so the top shell transparency never applies.
    """
    transparency = chem.transparency[material].astype(jnp.float32)
    y_size = int(material.shape[1])
    ones = jnp.ones((int(material.shape[0]), 1, int(material.shape[2])), dtype=jnp.float32)
    if y_size <= 2:
        return jnp.broadcast_to(ones, material.shape).astype(jnp.bfloat16)
    interior = transparency[:, 1:-1, :]
    # cum[i] is the product of interior transparencies from row i to the top.
    cum = jnp.cumprod(interior[:, ::-1, :], axis=1)[:, ::-1, :]
    # Interior light shifts cum by one row: the top interior row gets 1.0.
    light_interior = jnp.concatenate([cum[:, 1:, :], ones], axis=1)
    # The bottom shell row multiplies the bottom interior row by its transparency.
    light_bottom = cum[:, :1, :]
    light = jnp.concatenate([light_bottom, light_interior, ones], axis=1)
    return light.astype(jnp.bfloat16)
