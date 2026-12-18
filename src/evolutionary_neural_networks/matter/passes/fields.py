"""Fields pass: coarse odor and sound diffusion (ADR 0012, sections 3 and 5).

This module is layer 3. It imports layers 1 and 2 only, and never
another pass. It never names a material. It reads only the `odor`
chemistry array and the coarse cell fields.

Both coarse fields update as `decay * (field + coeff` times
the sum of `neighbor - field` over the six face neighbors), then
clamp at zero from below. The decay factor per tick is
`0.5 ** (chem.tick_s / half_life_s)` in float32, with
`ODOR_HALF_LIFE_S` for odor and `SOUND_HALF_LIFE_S` for sound. Both
half-lives give a factor of 0.9 at the default tick of 0.05 seconds,
as before. The diffusion coefficient per tick is
`minimum(DIFFUSE_RATE_PER_S * chem.tick_s, MAX_DIFFUSE_COEFF)` with
`MAX_DIFFUSE_COEFF = 1 / 6`, which is 0.15 at the default tick. The 1/6
cap keeps the 6-neighbor explicit Laplacian a convex combination at
large ticks (`test_fields_large_tick_stays_monotone`). Edge neighbors
replicate the border cell. Sound has no sources in this slice, because
bodies add sound in a later slice.

Odor sources add after decay and diffusion. Each material adds
its `odor` rate pooled to the coarse grid by the mean over its
2 by 2 by 2 block, so one source cell in a block adds one eighth
of its rate to that coarse cell per tick. Both fields store back
as bfloat16. The key and the block phase are unused, because the
update is deterministic.
"""

import functools
import operator

import jax
import jax.numpy as jnp

from ..cells import FACE_NEIGHBOR_SLICES, Cells
from ..chemistry import Chemistry

# Half-lives in seconds, chosen so the per-tick factor at a 0.05 second
# tick is 0.9: half_life = tick_s * log(0.5) / log(0.9).
ODOR_HALF_LIFE_S = 0.3289406739480292
SOUND_HALF_LIFE_S = 0.3289406739480292
DIFFUSE_RATE_PER_S = 3.0
# 6-neighbor explicit Laplacian convex-combination bound (test_fields_large_tick_stays_monotone).
MAX_DIFFUSE_COEFF = 1.0 / 6.0


def _diffuse(field_f: jax.Array, decay: jax.Array, coeff: jax.Array) -> jax.Array:
    """Decay and diffuse one coarse field, clamped at zero from below."""
    padded = jnp.pad(field_f, 1, mode="edge")
    neighbor_sum = functools.reduce(operator.add, (padded[neighbor] for neighbor in FACE_NEIGHBOR_SLICES))
    diffused = decay * (field_f + coeff * (neighbor_sum - 6.0 * field_f))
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
    coeff = jnp.minimum(jnp.float32(DIFFUSE_RATE_PER_S) * chem.tick_s, jnp.float32(MAX_DIFFUSE_COEFF))
    odor_decay = jnp.power(jnp.float32(0.5), chem.tick_s / jnp.float32(ODOR_HALF_LIFE_S)).astype(jnp.float32)
    sound_decay = jnp.power(jnp.float32(0.5), chem.tick_s / jnp.float32(SOUND_HALF_LIFE_S)).astype(jnp.float32)
    odor_new = _diffuse(cells.odor.astype(jnp.float32), odor_decay, coeff) + _pool_odor(
        cells.material, chem, cells.odor.shape
    )
    odor_new = jnp.maximum(odor_new, 0.0)
    sound_new = _diffuse(cells.sound.astype(jnp.float32), sound_decay, coeff)
    return cells.replace(odor=odor_new.astype(jnp.bfloat16), sound=sound_new.astype(jnp.bfloat16))
