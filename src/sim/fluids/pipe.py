"""Select closed pipe paths in native code and update their motion."""

import flax.struct
import jax
import jax.numpy as jnp

from sim import native
from sim.cells import Cells
from sim.chemistry import Chemistry
from sim.fluids.parcels import (
    GRAVITY_M_S2,
    REST_M_S,
    face_neighbors,
    fluid_density,
    gather_parcels,
)
from sim.schema.base import GAS, LIQUID


@flax.struct.dataclass
class PipeFlow:
    """Signed motion on the positive X, Y and Z faces of each cell in a filled pipe."""

    velocity_m_s: jax.Array
    displacement: jax.Array


def initial_pipe_flow(cells: Cells) -> PipeFlow:
    """Start at rest. Reinitialize after changing the pipe geometry or contents."""
    rest = jnp.zeros((3, *cells.material.shape), jnp.float32)
    return PipeFlow(rest, rest)


def _pairwise_sum(values):
    """Use the same addition order for a pipe alone and in a batch (test_pipe_motion)."""
    flat = values.ravel()
    size = 1 << (flat.size - 1).bit_length()
    flat = jnp.pad(flat, (0, size - flat.size))
    while flat.size > 1:
        middle = flat.size // 2
        flat = flat[:middle] + flat[middle:]
    return flat[0]


def _motion(density, viscosity, velocity, displacement, sources, dt, length, height, neighbors):
    """Solve one common speed by summing the momentum equations around the loop.

    Pressure differences telescope on a closed path. Each parcel contributes
    its weight along its outgoing edge, inertia and one-cell viscous drag.
    """
    shape = density.shape
    ids = jnp.arange(sources.size)
    positive = neighbors[1::2]
    forward = (sources[positive] == ids) & (positive != ids)
    backward = (sources == positive) & (positive != ids)
    direction = (forward.astype(jnp.float32) - backward).reshape(3, *shape)
    active = sources != ids
    rho = density.ravel()[sources]
    load = _pairwise_sum(rho * (height[sources] - height)) * GRAVITY_M_S2 * length
    inertia = _pairwise_sum(jnp.where(active, rho, 0.0))
    drag = _pairwise_sum(jnp.where(active, viscosity.ravel(), 0.0)) / length**2
    count = jnp.maximum(1, jnp.sum(active))
    previous = _pairwise_sum(velocity * direction) / count
    pending = _pairwise_sum(displacement * direction) / count
    momentum = previous * inertia
    speed = (momentum + dt * load / length) / jnp.where(inertia > 0, inertia + dt * drag, 1.0)
    # Small impulses accumulate under load (test_small_timestep_accumulates_acceleration_until_transport).
    speed = jnp.where((load > 0) | (speed > REST_M_S), jnp.maximum(speed, 0.0), 0.0)
    distance = jnp.where(speed > 0, pending + jnp.minimum(speed * dt / length, 1.0), 0.0)
    return direction, speed, distance


def pipe_flow_pass(cells: Cells, chem: Chemistry, flow: PipeFlow) -> tuple[Cells, PipeFlow]:
    """Advance disjoint closed paths between open surfaces of the same liquid.

    This reference isolates filled channels with a gas return path. It assumes
    a stationary pipe and resets only the faces of a completed cycle.
    """
    if not native.enabled(cells, chem, jax.random.key(0)):
        moved, result = native.reference_function("fluids.pipe", "pipe_flow_pass")(cells, chem, flow)
        return moved, PipeFlow(result.velocity_m_s, result.displacement)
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
        remaining, sources = native.pipe_sources(cells.material, gas, remaining, used)
        direction, speed, distance = _motion(
            fluid_density(cells, chem),
            chem.viscosity[cells.material],
            flow.velocity_m_s,
            flow.displacement,
            sources,
            chem.tick_s,
            chem.cell_size_m,
            height,
            neighbors,
        )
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
