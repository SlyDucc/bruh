"""Project predicted fluid face velocities in filled regions for ADR 0020."""

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Cells, effective_density
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.schema.base import GAS, LIQUID


def _face_mobility(cells, chem):
    """Use the inertia of the two half cells that meet at each face."""
    shape = cells.material.shape
    coords = jnp.indices(shape)
    interior = jnp.all((coords > 0) & (coords < jnp.array(shape)[:, None, None, None] - 1), axis=0)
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
        vertical = jnp.sign(velocity[1]) * jnp.maximum(jnp.abs(velocity[1]) - interface, 0.0)
        velocity = velocity.at[1].set(vertical)
    return velocity


def project_velocity(
    cells: Cells,
    chem: Chemistry,
    predicted_m_s: jax.Array,
    pressure_pa: jax.Array,
    iterations: int,
    *,
    open_faces=None,
    interface_pa=None,
) -> tuple[jax.Array, jax.Array]:
    """Return corrected velocities and gauge pressure for a fixed material layout.

    The predictor includes external forces such as gravity but excludes pressure.
    Entry [axis, x, y, z] points toward the positive neighbor. Start with zero
    pressure or a hydrostatic estimate and reuse the returned pressure next tick.
    Only differences matter within each connected pocket. Reinitialize on edits.
    This closed-region solve includes both gas and liquid in the volume balance.
    """
    mobility = _face_mobility(cells, chem)
    if open_faces is not None:
        mobility = jnp.where(open_faces, mobility, 0.0)
    predicted = jnp.where(mobility > 0, predicted_m_s, 0.0)
    response = mobility * chem.tick_s
    interface = None if interface_pa is None else response[1] * interface_pa
    total = jnp.sum(mobility + _incoming(mobility), axis=0)
    pressure = jnp.where(total > 0, pressure_pa, 0.0)
    diagonal = total * chem.tick_s
    weight = (2.0 / 3.0) / jnp.where(diagonal > 0, diagonal, jnp.inf)

    def relax(_, state):
        current, rounding = state
        velocity = _correct(predicted, response, current, interface)
        imbalance = jnp.sum(_incoming(velocity) - velocity, axis=0)
        # Under-relax Jacobi to damp the alternating error on a bipartite grid.
        # Carry rounding error so late corrections can accumulate at high hydrostatic pressures.
        increment = weight * imbalance - rounding
        updated = current + increment
        return updated, (updated - current) - increment

    pressure, _ = jax.lax.fori_loop(0, iterations, relax, (pressure, jnp.zeros_like(pressure)))
    return _correct(predicted, response, pressure, interface), pressure
