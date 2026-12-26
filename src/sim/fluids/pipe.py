"""Select closed pipe paths in native code and update their motion."""

import math
from functools import partial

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


def _face_sum(values):
    flat = values.ravel()
    return jax.lax.fori_loop(0, flat.size, lambda i, total: total + flat[i], jnp.float32(0))


def _lane_sum(values):
    """Accumulate eight columns at a time, then combine halves in the XLA CPU reduction order."""
    tail = -values.shape[-1] % 8
    if tail:
        values = jnp.pad(values, [(0, 0)] * (values.ndim - 1) + [(0, tail)])
    lanes = values.reshape(*values.shape[:-1], -1, 8).sum(axis=-2)
    for width in (4, 2, 1):
        lanes = lanes[..., :width] + lanes[..., width:]
    return lanes[..., 0]


def _cell_sum(values):
    """Match the centered 32-cell reduction windows of a small CPU loop under vmap."""
    pad = (-values.size % 32) // 2
    windows = jnp.pad(values, (pad, pad)).reshape(-1, 32)
    narrow = not native._cpu_fuses_multiply_add()
    partials = windows.sum(axis=1) if pad and narrow else _lane_sum(windows)
    if narrow and partials.size < 16 and partials.size % 4:
        return partials.sum()
    return _lane_sum(partials)


@jax.custom_batching.custom_vmap
def _cpu_motion(*inputs):
    """Pass the complete batch shape to the reduction code, including nested maps."""
    batch = inputs[0].shape[:-3]
    solve = partial(_motion, worlds=math.prod(batch) if batch else None)
    for _ in batch:
        solve = jax.vmap(solve)
    return solve(*inputs)


@_cpu_motion.def_vmap
def _batch_motion(size, mapped, *inputs):
    args = (x if b else jnp.broadcast_to(x, (size, *x.shape)) for x, b in zip(inputs, mapped, strict=True))
    return _cpu_motion(*args), (True, True, True)


def _motion(density, viscosity, velocity, displacement, sources, dt, length, height, neighbors, *, worlds=None):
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
    # Below 4096 faces XLA compiles a mapped CPU loop as one function. The FFI search
    # splits that function, so spell out its cell and face sum orders (test_pipe_motion).
    small = worlds is not None and velocity.size * worlds < 4096
    cell_sum = _cell_sum if small else jnp.sum
    face_sum = _face_sum if small else jnp.sum
    load = cell_sum(rho * (height[sources] - height)) * GRAVITY_M_S2 * length
    inertia = cell_sum(jnp.where(active, rho, 0.0))
    drag = cell_sum(jnp.where(active, viscosity.ravel(), 0.0)) / length**2
    count = jnp.maximum(1, jnp.sum(active))
    previous = face_sum(velocity * direction) / count
    pending = face_sum(displacement * direction) / count
    momentum = previous * inertia
    # On small CPU loops XLA rounds momentum before adding the impulse. A custom call
    # inside the loop changes which product fuses into the sum (test_pipe_motion).
    if jax.default_backend() == "cpu" and worlds is None and velocity.size < 4096:
        momentum = jax.lax.optimization_barrier(momentum)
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
    solve = _cpu_motion if jax.default_backend() == "cpu" else _motion

    def more(state):
        remaining = state[0]
        highest = jnp.max(jnp.where(remaining, height, -1))
        lowest = jnp.min(jnp.where(remaining, height, material.size))
        return highest > lowest + 1

    def advance(state):
        remaining, used, gather, motion = state
        remaining, sources = native.pipe_sources(cells.material, gas, remaining, used)
        direction, speed, distance = solve(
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
