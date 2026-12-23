"""Cell aging: the age step of each tick and the staggered starting ages (ADR 0012, section 2).

Age is capped at 255. A cell that reaches `max_age` with `age_into` set becomes `age_into` with age 0 and burn 0.
"""

import jax
import jax.numpy as jnp

from ...cells import Cells
from ...chemistry import Chemistry

_AGE_CAP = 255


def advance_age(cells: Cells, chem: Chemistry) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance age by one (cap 255) and apply `age_into` at `max_age`; return `(material, age, burn)`."""
    material = cells.material
    new_age = jnp.minimum(cells.age.astype(jnp.int32) + 1, _AGE_CAP)
    max_age = chem.max_age[material]
    age_into = chem.age_into[material]
    transform = (max_age > 0) & (new_age >= max_age) & (age_into >= 0)
    new_material = jnp.where(transform, age_into, material.astype(jnp.int32)).astype(jnp.uint8)
    new_age_u8 = jnp.where(transform, 0, new_age).astype(jnp.uint8)
    new_burn = jnp.where(transform, jnp.uint8(0), cells.burn)
    return new_material, new_age_u8, new_burn


def stagger_ages(cells: Cells, chem: Chemistry, seed: int, max_fraction: float = 0.80) -> Cells:
    """Assign seeded random initial ages in `[0, floor(max_fraction * max_age))` to aging cells.

    Prevents starting cohorts placed at `age = 0` from aging and rotting in synchronized waves.
    Non-aging materials (`max_age == 0`) keep `age = 0`.
    """
    cap = jnp.floor(chem.max_age[cells.material].astype(jnp.float32) * jnp.float32(max_fraction)).astype(jnp.int32)
    key = jax.random.fold_in(jax.random.PRNGKey(int(seed)), 0x5A17)
    # Draw in [0, 1) and scale per cell so every material uses its own `max_age` cap in one vector op.
    scaled = jnp.floor(jax.random.uniform(key, cells.material.shape, dtype=jnp.float32) * cap.astype(jnp.float32))
    age = jnp.where(cap > 1, scaled, jnp.float32(0.0)).astype(jnp.uint8)
    return cells.replace(age=age)
