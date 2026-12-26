"""Project predicted fluid face velocities in filled regions for ADR 0020."""

import jax
import jax.numpy as jnp

from sim import native
from sim.cells import Cells, effective_density, interior_mask
from sim.chemistry import Chemistry
from sim.schema.base import GAS, LIQUID


def _face_mobility(cells, chem):
    """Use the inertia of the two half cells that meet at each face."""
    interior = interior_mask(cells.material.shape)
    state = chem.state[cells.material]
    rho = effective_density(chem, cells.material, cells.temp)
    fluid = interior & ((state == LIQUID) | (state == GAS)) & (rho > 0)
    response = []
    for axis in range(3):
        open_face = fluid & jnp.roll(fluid, -1, axis)
        density = 0.5 * (rho + jnp.roll(rho, -1, axis))
        scale = 1.0 / (chem.cell_size_m * jnp.where(open_face, density, 1.0))
        response.append(jnp.where(open_face, scale, 0.0))
    return jnp.stack(response)


def _incoming(faces):
    return jnp.stack([jnp.roll(faces[axis], 1, axis) for axis in range(3)])


def _correct(predicted, response, pressure, interface):
    drop = jnp.stack([pressure - jnp.roll(pressure, -1, axis) for axis in range(3)])
    velocity = predicted + response * drop
    if interface is not None:
        # A whole parcel crosses the interface with its own density. The half-cell
        # average alone would exchange the higher side of an odd-volume pipe forever.
        velocity = jnp.sign(velocity) * jnp.maximum(jnp.abs(velocity) - interface, 0.0)
    return velocity


def project_velocity(
    cells: Cells,
    chem: Chemistry,
    predicted_m_s: jax.Array,
    pressure_pa: jax.Array,
    iterations: int,
    *,
    interface_pa=None,
) -> tuple[jax.Array, jax.Array]:
    """Return corrected velocities and gauge pressure for a fixed material layout.

    The predictor includes external forces such as gravity but excludes pressure.
    Entry [axis, x, y, z] points toward the positive neighbor. Start with zero
    pressure or a hydrostatic estimate and reuse the returned pressure next tick.
    Only differences matter within each connected pocket. Reinitialize on edits.
    This closed-region solve includes both gas and liquid in the volume balance.
    """
    key = jax.random.key(0)
    if pressure_pa.dtype != jnp.float32 or predicted_m_s.dtype != jnp.float32 or not native.enabled(cells, chem, key):
        return native.reference_function("fluids.pressure", "project_velocity")(
            cells, chem, predicted_m_s, pressure_pa, iterations, interface_pa=interface_pa
        )
    # XLA folds fixed layouts into the diagonal and may fuse the final face correction differently under vmap.
    mobility = _face_mobility(cells, chem)
    predicted = jnp.where(mobility > 0, predicted_m_s, 0.0)
    response = mobility * chem.tick_s
    interface = None if interface_pa is None else response * interface_pa
    total = jnp.sum(mobility + _incoming(mobility), axis=0)
    pressure = jnp.where(total > 0, pressure_pa, 0.0)
    diagonal = total * chem.tick_s
    weight = (2.0 / 3.0) / jnp.where(diagonal > 0, diagonal, jnp.inf)

    def solve(op, state, count):
        # Keep shared faces computed once before vmap broadcasts them. Recomputing them inside the
        # final correction changes CPU multiply-add rounding on the z faces.
        faces, threshold = jax.lax.optimization_barrier((predicted, interface))
        system = state, response, faces, weight
        return native.direct(op, cells, chem, key, 0, iterations=count, projection=system, interface=threshold)

    if not isinstance(iterations, int):
        # A traced count can differ per world. Carry both arrays through the device loop.
        def sweep(_, state):
            return solve(native.Operation.PROJECT, state, 1)

        pressure, _ = jax.lax.fori_loop(0, iterations, sweep, (pressure, jnp.zeros_like(pressure)))
    elif iterations > 1:
        pressure = solve(native.Operation.RELAX, pressure, iterations)
    elif iterations == 1:
        # A single sweep fuses into the face calculations. Keep the two loop outputs for eager vmap rounding.
        def single(_, state):
            current, rounding = state
            velocity = _correct(predicted, response, current, interface)
            imbalance = jnp.sum(_incoming(velocity) - velocity, axis=0)
            increment = weight * imbalance - rounding
            return current + increment, increment

        pressure, _ = jax.lax.fori_loop(0, 1, single, (pressure, jnp.zeros_like(pressure)))
    return _correct(predicted, response, pressure, interface), pressure
