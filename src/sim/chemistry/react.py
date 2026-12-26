"""Resolve contact reactions in shifted blocks."""

import jax

from sim import native
from sim.cells import Cells
from sim.cells import block_offset as block_offset
from sim.cells import block_valid_axes as block_valid_axes
from sim.cells import from_corners as from_corners
from sim.cells import to_corners as to_corners
from sim.chemistry import Chemistry


def react_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Resolve contact reactions in shifted blocks."""
    if not native.enabled(cells, chem, key):
        return native.reference_function("chemistry.react", "react_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.REACT, cells, chem, key, phase)


def cuda_react_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use the native react pass on the current device."""
    return react_pass(cells, chem, key, phase)
