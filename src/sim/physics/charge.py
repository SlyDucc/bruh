"""Diffuse charge and transform charged materials."""

import jax

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry

CHARGE_RATE_PER_S = 3.0
# 6-neighbor explicit Laplacian convex-combination bound (test_charge_large_tick_stays_bounded_and_non_oscillatory).
MAX_CHARGE_COEFF = 1.0 / 6.0


def charge_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Diffuse charge and transform charged materials."""
    if key is None:
        key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        return native.reference_function("physics.charge", "charge_pass")(cells, chem, key, phase)
    return native.direct(native.Operation.CHARGE, cells, chem, key, 0)


def cuda_charge_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use the native charge pass on the current device."""
    return charge_pass(cells, chem, key, phase)
