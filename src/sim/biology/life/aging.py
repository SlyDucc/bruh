"""Cell aging: the age step of each tick and the staggered starting ages (ADR 0012, section 2).

Age is capped at 255. A cell that reaches `max_age` with `age_into` set becomes `age_into` with age 0 and burn 0.
"""

import jax
import jax.numpy as jnp

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry


def advance_age(cells: Cells, chem: Chemistry) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return material, age and burn after a single aging step."""
    key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        return native.reference_function("biology.life.aging", "advance_age")(cells, chem)
    out = native.direct(native.Operation.AGE, cells, chem, key, 0)
    return out.material, out.age, out.burn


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
