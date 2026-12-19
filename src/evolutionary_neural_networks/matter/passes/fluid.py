"""Model buoyancy, closed transport cycles and gas diffusion for ADR 0020."""

import flax.struct
import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Cells, block_offset, effective_density, from_corners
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


def _transport(cells, carry):
    return cells.replace(
        material=carry(cells.material),
        temp=carry(cells.temp),
        charge=carry(cells.charge),
        burn=carry(cells.burn),
        age=carry(cells.age),
        moisture=None if cells.moisture is None else carry(cells.moisture),
    )


def _exchange(cells, accepted):
    below = jnp.pad(accepted, ((0, 0), (1, 0), (0, 0)))
    above = jnp.pad(accepted, ((0, 0), (0, 1), (0, 0)))
    source = jnp.arange(cells.material.shape[1])[None, :, None] + above - below

    def carry(field):
        return jnp.take_along_axis(field, source, axis=1)

    return _transport(cells, carry), below | above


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


@flax.struct.dataclass
class PipeFlow:
    """Signed motion on the positive X, Y and Z faces of each cell in a filled pipe."""

    velocity_m_s: jax.Array
    displacement: jax.Array


def initial_pipe_flow(cells: Cells) -> PipeFlow:
    """Start at rest. Reinitialize after changing the pipe geometry or contents."""
    rest = jnp.zeros((3, *cells.material.shape), jnp.float32)
    return PipeFlow(rest, rest)


def _neighbors(shape):
    """Use a self edge at the boundary so a search cannot cross the shell."""
    grid_size = shape[0] * shape[1] * shape[2]
    grid = jnp.arange(grid_size).reshape(shape)
    adjacent = []
    for axis in range(3):
        for offset in (-1, 1):
            index = jnp.arange(shape[axis]) + offset
            adjacent.append(jnp.take(grid, index, axis=axis, mode="clip"))
    return jnp.stack(adjacent).reshape(6, grid_size)


def _parents(neighbors, allowed, root):
    """Expand one face at a time and retain a shortest path back to the root."""
    ids = jnp.arange(allowed.size)
    parents = jnp.where(ids == root, ids, -1)

    def expand(state):
        previous, _ = state
        reached = previous[neighbors] >= 0
        first = jnp.argmax(reached, axis=0)
        new = allowed & (previous < 0) & jnp.any(reached, axis=0)
        return jnp.where(new, neighbors[first, ids], previous), jnp.any(new)

    return jax.lax.while_loop(lambda state: state[1], expand, (parents, True))[0]


def _cycle_sources(ids, parents, end, gas_parents, outlet, start):
    """Build the snapshot gather indices for both limbs of the closed loop."""

    def liquid(pair):
        sources, cell = pair
        return sources.at[cell].set(parents[cell]), parents[cell]

    def gas(pair):
        sources, cell = pair
        return sources.at[gas_parents[cell]].set(cell), gas_parents[cell]

    sources, _ = jax.lax.while_loop(lambda p: p[1] != start, liquid, (ids, end))
    sources, top = jax.lax.while_loop(lambda p: gas_parents[p[1]] != p[1], gas, (sources, outlet))
    return sources.at[outlet].set(end).at[start].set(top)


def _pipe_sources(material, gas, remaining, used, height, neighbors):
    """Find one cycle and retire the surfaces in its connected region for this tick."""
    ids = jnp.arange(material.size)
    above = neighbors[3]
    start = jnp.argmax(jnp.where(remaining, height, -1))
    parents = _parents(neighbors, (material == material[start]) & ~used, start)
    gas_parents = _parents(neighbors, gas & ~used, above[start])
    connected = remaining & (parents >= 0) & (gas_parents[above] >= 0)
    # Filling the next cell must lower gravitational potential, even after rounding to whole cells.
    eligible = connected & (height + 1 < height[start])
    end = jnp.argmin(jnp.where(eligible, height, material.size))
    found = jnp.any(eligible)
    end = jnp.where(found, end, start)  # vmap can evaluate both branches of the path search.
    sources = jax.lax.cond(
        found, lambda: _cycle_sources(ids, parents, end, gas_parents, above[end], start), lambda: ids
    )
    return remaining & ~connected, sources


def _pipe_motion(cells, chem, flow, sources, height, neighbors):
    """Solve one common speed by summing the momentum equations around the loop.

    Pressure differences telescope on a closed path. Each parcel contributes
    its weight along its outgoing edge, inertia and one-cell viscous drag.
    """
    shape = cells.material.shape
    ids = jnp.arange(sources.size)
    positive = neighbors[1::2]
    forward = (sources[positive] == ids) & (positive != ids)
    backward = (sources == positive) & (positive != ids)
    direction = (forward.astype(jnp.float32) - backward).reshape(3, *shape)
    active = sources != ids
    rho = _density(cells, chem).ravel()[sources]
    load = jnp.sum(rho * (height[sources] - height)) * _GRAVITY_M_S2 * chem.cell_size_m
    inertia = jnp.sum(jnp.where(active, rho, 0.0))
    drag = jnp.sum(jnp.where(active, chem.viscosity[cells.material].ravel(), 0.0)) / chem.cell_size_m**2
    count = jnp.maximum(1, jnp.sum(active))
    previous = jnp.sum(flow.velocity_m_s * direction) / count
    pending = jnp.sum(flow.displacement * direction) / count
    dt = chem.tick_s
    speed = (previous * inertia + dt * load / chem.cell_size_m) / jnp.where(inertia > 0, inertia + dt * drag, 1.0)
    # Small impulses accumulate under load (test_small_timestep_accumulates_acceleration_until_transport).
    speed = jnp.where((load > 0) | (speed > _REST_M_S), jnp.maximum(speed, 0.0), 0.0)
    distance = jnp.where(speed > 0, pending + jnp.minimum(speed * dt / chem.cell_size_m, 1.0), 0.0)
    return direction, speed, distance


def pipe_flow_pass(cells: Cells, chem: Chemistry, flow: PipeFlow) -> tuple[Cells, PipeFlow]:
    """Advance disjoint closed paths between open surfaces of the same liquid.

    This reference isolates filled channels with a gas return path. It assumes
    a stationary pipe and resets only the faces of a completed cycle.
    """
    shape = cells.material.shape
    neighbors = _neighbors(shape)
    height = jnp.indices(shape)[1].ravel()
    material = cells.material.ravel()
    state = chem.state[material]
    gas = state == GAS
    surface = (state == LIQUID) & gas[neighbors[3]]
    ids = jnp.arange(material.size)

    def more(state):
        remaining = state[0]
        highest = jnp.max(jnp.where(remaining, height, -1))
        lowest = jnp.min(jnp.where(remaining, height, material.size))
        return highest > lowest + 1

    def advance(state):
        remaining, used, gather, motion = state
        remaining, sources = _pipe_sources(material, gas, remaining, used, height, neighbors)
        direction, speed, distance = _pipe_motion(cells, chem, flow, sources, height, neighbors)
        ready = distance >= 1.0
        active = sources != ids
        gather = jnp.where(ready & active, sources, gather)
        # Reserve pending paths too, so independent cycles can keep their own motion histories.
        used = used | (active & (speed > 0))
        remaining = remaining & ~used & ~used[neighbors[3]]
        pending = jnp.where(ready, 0.0, direction)
        motion = PipeFlow(motion.velocity_m_s + pending * speed, motion.displacement + pending * distance)
        return remaining, used, gather, motion

    initial = surface, jnp.zeros_like(surface), ids, initial_pipe_flow(cells)
    _, _, gather, motion = jax.lax.while_loop(more, advance, initial)

    return _gather_parcels(cells, gather), motion


def _gather_parcels(cells, sources):
    def carry(field):
        return field.ravel()[sources].reshape(field.shape)

    return _transport(cells, carry)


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
    shape = cells.material.shape
    coords = jnp.indices(shape)
    interior = jnp.all((coords > 0) & (coords < jnp.array(shape)[:, None, None, None] - 1), axis=0)
    if reserved is not None:
        interior = interior & ~reserved
    material = cells.material.ravel()
    gas = (chem.state[material] == GAS) & interior.ravel()
    ids = jnp.arange(material.size)

    offset_key, axis_key, exchange_key = jax.random.split(key, 3)
    offset = block_offset(jax.random.randint(offset_key, (), 0, 8))
    axes = jax.random.randint(axis_key, tuple(n // 2 for n in shape), 0, 3)
    axis = from_corners((axes,) * 8, offset).ravel()
    coordinate = coords.reshape(3, -1)[axis, ids]
    lower = (coordinate % 2) == jnp.stack(offset)[axis]
    stride = jnp.array([shape[1] * shape[2], shape[2], 1])[axis]
    partner = jnp.where(gas, ids + jnp.where(lower, stride, -stride), ids)
    eligible = gas & gas[partner] & (material != material[partner])

    # Both endpoints use the draw at the lower coordinate to keep the exchange atomic.
    chance = jnp.clip(6 * diffusivity_m2_s * chem.tick_s / chem.cell_size_m**2, 0.0, 1.0)
    draw = jax.random.uniform(exchange_key, material.shape)
    exchange = eligible & (draw[jnp.minimum(ids, partner)] < chance)
    sources = jnp.where(exchange, partner, ids)

    return _gather_parcels(cells, sources)
