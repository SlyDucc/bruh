"""Model vertical fluid exchanges in isolated columns for the first part of ADR 0020."""

import flax.struct
import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Cells, effective_density
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.schema.base import GAS, LIQUID

_GRAVITY_M_S2 = 9.81
_REST_M_S = 1e-5


@flax.struct.dataclass
class ColumnFlow:
    """Gauge pressure at cell bottoms and motion from y to y+1 on each interior face.

    Velocity is in m/s and displacement in cell widths. Negative values point down.
    """

    pressure_pa: jax.Array
    velocity_m_s: jax.Array
    displacement: jax.Array


def _density(cells, chem):
    state = chem.state[cells.material]
    fluid = (state == LIQUID) | (state == GAS)
    return jnp.where(fluid, effective_density(chem, cells.material, cells.temp), 0.0)


def _pressure(density, spacing):
    """Integrate from the top of each contiguous fluid segment, including overlying gas."""

    def add_weight(load, rho):
        pressure = jnp.where(rho > 0, load + rho * (_GRAVITY_M_S2 * spacing), 0.0)
        return pressure, pressure

    top = jnp.zeros_like(density[:, 0])
    _, pressure = jax.lax.scan(add_weight, top, density.swapaxes(0, 1), reverse=True)
    return pressure.swapaxes(0, 1)


def initial_column_flow(cells: Cells, chem: Chemistry) -> ColumnFlow:
    """Start a column experiment at rest or rebuild it after external edits."""
    pressure = _pressure(_density(cells, chem), chem.cell_size_m)
    rest = jnp.zeros_like(pressure[:, 1:])
    return ColumnFlow(pressure, rest, rest)


def _predict(cells, chem, flow):
    """Compare the weight of a descending parcel with the pressure support below it."""
    rho = _density(cells, chem)
    lower, upper = rho[:, :-1], rho[:, 1:]
    unstable = (lower > 0) & (upper > lower)
    spacing, dt = chem.cell_size_m, chem.tick_s
    support = (flow.pressure_pa[:, :-1] - flow.pressure_pa[:, 1:]) / spacing
    acceleration = support / jnp.where(upper > 0, upper, 1.0) - _GRAVITY_M_S2
    viscosity = chem.viscosity[cells.material]
    # Approximate shear over one cell width with implicit viscous damping.
    drag = (viscosity[:, :-1] + viscosity[:, 1:]) / jnp.where(upper > 0, upper, 1.0) / spacing**2
    velocity = (flow.velocity_m_s + dt * acceleration) / (1 + dt * drag)
    velocity = jnp.where(unstable & (velocity < -_REST_M_S), velocity, 0.0)
    delta = jnp.clip(velocity * dt / spacing, -1.0, 1.0)
    pending = jnp.where(velocity == 0, 0.0, flow.displacement + delta)
    return velocity, pending


def _disjoint(ready):
    """Give the lower face priority when two transfers need the same parcel."""

    def select(previous, candidate):
        accepted = candidate & ~previous
        return accepted, accepted

    _, accepted = jax.lax.scan(select, jnp.zeros_like(ready[:, 0]), ready.swapaxes(0, 1))
    return accepted.swapaxes(0, 1)


def _exchange(cells, accepted):
    below = jnp.pad(accepted, ((0, 0), (1, 0), (0, 0)))
    above = jnp.pad(accepted, ((0, 0), (0, 1), (0, 0)))
    source = jnp.arange(cells.material.shape[1])[None, :, None] + above - below

    def carry(field):
        return jnp.take_along_axis(field, source, axis=1)

    return cells.replace(
        material=carry(cells.material),
        temp=carry(cells.temp),
        charge=carry(cells.charge),
        burn=carry(cells.burn),
        age=carry(cells.age),
    ), below | above


def column_flow_pass(cells: Cells, chem: Chemistry, flow: ColumnFlow) -> tuple[Cells, ColumnFlow]:
    """Advance vertical buoyancy alone, without powder slides or lateral transport.

    This column prototype carries motion only while denser fluid lies above lighter fluid.
    Once the pair is stable, it clears velocity and pending displacement immediately.
    It also resets faces touching an exchanged parcel. Gradual deceleration after
    stabilization remains part of the full ADR 0020 model.
    """
    velocity, pending = _predict(cells, chem, flow)
    accepted = _disjoint(pending <= -1.0)
    result, changed = _exchange(cells, accepted)
    # A new pair needs its own force history, including at a contested face.
    reset = changed[:, :-1] | changed[:, 1:]
    pressure = _pressure(_density(result, chem), chem.cell_size_m)
    return result, ColumnFlow(pressure, jnp.where(reset, 0.0, velocity), jnp.where(reset, 0.0, pending))
