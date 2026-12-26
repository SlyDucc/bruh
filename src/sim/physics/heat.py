"""Apply heat conduction, boundary temperatures and phase changes."""

import jax

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry


def heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Apply heat conduction, boundary temperatures and phase changes."""
    if not native.enabled(cells, chem, key):
        return native.reference_function("physics.heat", "heat_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.HEAT, cells, chem, key, 0)


def cuda_heat_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use the native heat pass on the current device."""
    return heat_pass(cells, chem, key, phase)
