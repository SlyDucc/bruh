"""Coordinate pressure, buoyancy, disjoint parcel transport and diffusion for ADR 0020."""

import jax
import jax.numpy as jnp

from sim import native
from sim.cells import Cells, FluidCells
from sim.cells import interior_mask as interior_mask
from sim.chemistry import Chemistry
from sim.fluids import parcels as parcels
from sim.fluids.diffusion import gas_diffusion_pass as gas_diffusion_pass
from sim.fluids.pressure import project_velocity as project_velocity
from sim.physics.move import move_pass as move_pass
from sim.schema.base import GAS as GAS
from sim.schema.base import LIQUID as LIQUID


def enable_flow(cells: Cells, chem: Chemistry) -> FluidCells:
    """Opt a grid into the face solver before entering a fixed-shape rollout."""
    if isinstance(cells, FluidCells):
        return cells
    key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        return native.reference_function("fluids.flow", "enable_flow")(cells, chem)
    pressure = jnp.zeros_like(cells.material, jnp.float32)
    rest = jnp.zeros((3, *pressure.shape), jnp.float32)
    exchange = jnp.zeros_like(pressure[:, 1:])
    state = FluidCells(
        **vars(cells),
        pressure_pa=pressure,
        velocity_m_s=rest,
        displacement=rest,
        exchange_m_s=exchange,
        exchange_displacement=exchange,
    )
    return native.direct(native.Operation.REFRESH, state, chem, key, 0)


def refresh_flow(cells, chem, changed, *, reload=None):
    """Invalidate incident faces and rebuild loaded columns after material or geometry changes."""
    if not isinstance(cells, FluidCells):
        return cells
    key = jax.random.key(0)
    if not native.enabled(cells, chem, key):
        return native.reference_function("fluids.flow", "refresh_flow")(cells, chem, changed, reload=reload)
    return native.direct(native.Operation.REFRESH, cells, chem, key, 0, changed=changed, reload=reload)


def flow_pass(cells: FluidCells, chem: Chemistry, key, phase, *, iterations=16, paths=True, diffusivity_m2_s=2e-5):
    """Advance fluid motion across the grid. The optional switches support cost measurements."""
    if not isinstance(iterations, int) or not isinstance(paths, bool) or not native.enabled(cells, chem, key):
        return native.reference_function("fluids.flow", "flow_pass")(
            cells, chem, key, phase, iterations=iterations, paths=paths, diffusivity_m2_s=diffusivity_m2_s
        )
    return native.direct(
        native.Operation.FLOW, cells, chem, key, phase, iterations=iterations, paths=paths, diffusivity=diffusivity_m2_s
    )
