"""Fields pass: coarse odor and sound diffusion (ADR 0012, sections 3 and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. It reads only the `odor`
chemistry array and the coarse cell fields.

Both coarse fields update as `DECAY * (field + DIFFUSE_RATE` times
the sum of `neighbor - field` over the six face neighbors), then
clamp at zero from below. Edge neighbors replicate the border
cell. The same constants drive odor and sound. Sound has no
sources in this slice, because bodies add sound in a later slice.

Odor sources add after decay and diffusion. Each material adds
its `odor` rate pooled to the coarse grid by the mean over its
2 by 2 by 2 block, so one source cell in a block adds one eighth
of its rate to that coarse cell per tick. Both fields store back
as bfloat16. The key and the block phase are unused, because the
update is deterministic.
"""

import jax
import jax.numpy as jnp

from ..cells import Cells
from ..chemistry import Chemistry

DECAY = 0.9
DIFFUSE_RATE = 0.15


def _diffuse(field_f: jax.Array) -> jax.Array:
    """Decay and diffuse one coarse field, clamped at zero from below."""
    padded = jnp.pad(field_f, 1, mode="edge")
    neighbor_sum = (
        padded[2:, 1:-1, 1:-1]
        + padded[:-2, 1:-1, 1:-1]
        + padded[1:-1, 2:, 1:-1]
        + padded[1:-1, :-2, 1:-1]
        + padded[1:-1, 1:-1, 2:]
        + padded[1:-1, 1:-1, :-2]
    )
    diffused = DECAY * (field_f + DIFFUSE_RATE * (neighbor_sum - 6.0 * field_f))
    return jnp.maximum(diffused, 0.0)


def _pool_odor(material: jax.Array, chem: Chemistry, coarse_shape: tuple[int, ...]) -> jax.Array:
    """Return each material odor rate pooled by 2 by 2 by 2 block means."""
    rates = chem.odor[material]
    coarse_x, coarse_y, coarse_z = (int(size) for size in coarse_shape)
    blocked = rates.reshape(coarse_x, 2, coarse_y, 2, coarse_z, 2)
    return blocked.mean(axis=(1, 3, 5))


def fields_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int) -> Cells:
    """Return new cells with decayed odor and sound and fresh odor sources.

    The key and the phase are unused, because the update is
    deterministic.
    """
    odor_new = _diffuse(cells.odor.astype(jnp.float32)) + _pool_odor(cells.material, chem, cells.odor.shape)
    odor_new = jnp.maximum(odor_new, 0.0)
    sound_new = _diffuse(cells.sound.astype(jnp.float32))
    return cells.replace(odor=odor_new.astype(jnp.bfloat16), sound=sound_new.astype(jnp.bfloat16))
