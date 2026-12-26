"""Heat, ignite and consume flammable material."""

import jax

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry

MAX_BURN_TEMP = 1000.0
AUTO_IGNITE_TEMP = 300.0
DRY_PER_PASS = 24


def fire_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Heat, ignite and consume flammable material."""
    if "air" not in chem.names:
        raise ValueError("The fire pass requires air in the catalog")
    if not native.enabled(cells, chem, key):
        return native.reference_function("chemistry.fire", "fire_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.FIRE, cells, chem, key, 0)


def cuda_fire_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use the native fire pass on the current device."""
    return fire_pass(cells, chem, key, phase)
