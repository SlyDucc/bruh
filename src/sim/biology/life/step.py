"""Run the native life pass and retain the standalone helper imports."""

import jax

from sim import native
from sim.biology.life.aging import advance_age as advance_age
from sim.biology.life.emit import apply_emits as apply_emits
from sim.biology.life.light import column_light as column_light
from sim.cells import Cells
from sim.cells import clamp_moisture as clamp_moisture
from sim.chemistry import Chemistry


def life_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Compute light, advance age and apply emit rules with the supplied world key."""
    if not native.enabled(cells, chem, key):
        return native.reference_function("biology.life.step", "life_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.LIFE, cells, chem, key, phase)
