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
    key = jax.random.PRNGKey(int(seed))
    return cells.replace(age=_initial_ages(cells.material, chem.max_age, key, max_fraction))


@jax.jit
def _initial_ages(material: jax.Array, max_age: jax.Array, key: jax.Array, max_fraction: float) -> jax.Array:
    """Draw the initial ages in one dispatch, with a new key for each world."""
    cap = jnp.floor(max_age[material].astype(jnp.float32) * jnp.float32(max_fraction)).astype(jnp.int32)
    key = jax.random.fold_in(key, 0x5A17)
    # Draw in [0, 1) and scale per cell so every material uses its own `max_age` cap in one vector op.
    scaled = jnp.floor(jax.random.uniform(key, material.shape, dtype=jnp.float32) * cap.astype(jnp.float32))
    return jnp.where(cap > 1, scaled, jnp.float32(0.0)).astype(jnp.uint8)
