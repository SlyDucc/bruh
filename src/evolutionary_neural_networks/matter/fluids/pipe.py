"""Model closed transport cycles in filled pipes as a reference for ADR 0020."""

import flax.struct
import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.fluids.parcels import (
    GRAVITY_M_S2,
    REST_M_S,
    face_neighbors,
    fluid_density,
    gather_parcels,
)
from evolutionary_neural_networks.matter.schema.base import GAS, LIQUID


@flax.struct.dataclass
class PipeFlow:
    """Signed motion on the positive X, Y and Z faces of each cell in a filled pipe."""

    velocity_m_s: jax.Array
    displacement: jax.Array


def initial_pipe_flow(cells: Cells) -> PipeFlow:
    """Start at rest. Reinitialize after changing the pipe geometry or contents."""
    rest = jnp.zeros((3, *cells.material.shape), jnp.float32)
    return PipeFlow(rest, rest)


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
    rho = fluid_density(cells, chem).ravel()[sources]
    load = jnp.sum(rho * (height[sources] - height)) * GRAVITY_M_S2 * chem.cell_size_m
    inertia = jnp.sum(jnp.where(active, rho, 0.0))
    drag = jnp.sum(jnp.where(active, chem.viscosity[cells.material].ravel(), 0.0)) / chem.cell_size_m**2
    count = jnp.maximum(1, jnp.sum(active))
    previous = jnp.sum(flow.velocity_m_s * direction) / count
    pending = jnp.sum(flow.displacement * direction) / count
    dt = chem.tick_s
    speed = (previous * inertia + dt * load / chem.cell_size_m) / jnp.where(inertia > 0, inertia + dt * drag, 1.0)
    # Small impulses accumulate under load (test_small_timestep_accumulates_acceleration_until_transport).
    speed = jnp.where((load > 0) | (speed > REST_M_S), jnp.maximum(speed, 0.0), 0.0)
    distance = jnp.where(speed > 0, pending + jnp.minimum(speed * dt / chem.cell_size_m, 1.0), 0.0)
    return direction, speed, distance


def pipe_flow_pass(cells: Cells, chem: Chemistry, flow: PipeFlow) -> tuple[Cells, PipeFlow]:
    """Advance disjoint closed paths between open surfaces of the same liquid.

    This reference isolates filled channels with a gas return path. It assumes
    a stationary pipe and resets only the faces of a completed cycle.
    """
    shape = cells.material.shape
    neighbors = face_neighbors(shape)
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

    return gather_parcels(cells, gather), motion
