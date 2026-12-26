"""Apply structural support, breaking and falling."""

from __future__ import annotations

import jax

from sim import native
from sim.cells import Cells
from sim.cells import effective_density as effective_density
from sim.chemistry import Chemistry


def support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Apply structural support, breaking and falling."""
    if key is None:
        key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        return native.reference_function("physics.support", "support_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.SUPPORT, cells, chem, key, 0)


def cuda_support_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use the native support pass on the current device."""
    return support_pass(cells, chem, key, phase)
