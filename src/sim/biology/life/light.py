"""Light falling through each vertical column of a material grid."""

import jax
import jax.numpy as jnp

from sim import native
from sim.chemistry import Chemistry


def _pad_below_sky(material):
    dx, dy, dz = (max(4 - n, n % 2) for n in material.shape)
    if dx or dy or dz:
        material = jnp.pad(material, ((0, dx), (dy, 0), (0, dz)))
    return material, dy


def column_light(material: jax.Array, chem: Chemistry) -> jax.Array:
    """Return bfloat16 light, with full sunlight on the top shell and the first interior row."""
    if native._reference.get():
        return native.reference_function("biology.life.light", "column_light")(material, chem)
    nx, ny, nz = material.shape
    material, bottom = _pad_below_sky(material)
    state = material.astype(jnp.uint8), jnp.empty_like(material, dtype=jnp.bfloat16)
    _, light = native.direct(native.Operation.LIGHT, state, chem, jax.random.key(0), 0)
    return light[:nx, bottom : bottom + ny, :nz]
