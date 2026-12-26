"""Exchange unlike gas parcels by random diffusion for ADR 0020."""

import jax

from sim import native
from sim.cells import Cells
from sim.cells import block_offset as block_offset
from sim.cells import from_corners as from_corners
from sim.cells import interior_mask as interior_mask
from sim.chemistry import Chemistry
from sim.fluids.parcels import gather_parcels as gather_parcels
from sim.schema.base import GAS as GAS


def gas_diffusion_pass(
    cells: Cells, chem: Chemistry, key: jax.Array, diffusivity_m2_s: float | jax.Array, *, reserved=None
) -> Cells:
    """Exchange unlike gas parcels without adding bulk velocity or displacement.

    Each shifted 2x2x2 block independently selects an axis. The shared offset
    still correlates face parity across blocks. Each face has probability
    D dt / dx² of exchanging for 0 <= D dt / dx² <= 1/6. Above that range
    the probability saturates at 1/6 (test_saturation_and_distant_interfaces).
    The caller supplies one mass diffusivity for the mixture.
    """
    if not native.enabled(cells, chem, key):
        return native.reference_function("fluids.diffusion", "gas_diffusion_pass")(
            cells, chem, key, diffusivity_m2_s, reserved=reserved
        )
    return native.direct(native.Operation.DIFFUSE, cells, chem, key, 0, diffusivity=diffusivity_m2_s, reserved=reserved)
