"""Coordinate pressure, buoyancy, disjoint parcel transport and diffusion for ADR 0020."""

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Cells, FluidCells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.fluids import parcels
from evolutionary_neural_networks.matter.fluids.diffusion import gas_diffusion_pass
from evolutionary_neural_networks.matter.fluids.pressure import project_velocity
from evolutionary_neural_networks.matter.physics.move import move_pass
from evolutionary_neural_networks.matter.schema.base import GAS, LIQUID


def _shell(shape):
    coords = jnp.indices(shape)
    return jnp.any((coords == 0) | (coords == jnp.array(shape)[:, None, None, None] - 1), axis=0)


def _hydrostatic(cells, chem, changed):
    """Load only contiguous segments below edits, with equal gas head at equal elevations."""
    rho = jnp.where(_shell(cells.material.shape), 0.0, parcels.fluid_density(cells, chem))
    gas = chem.state[cells.material] == GAS
    weight = rho * (parcels.GRAVITY_M_S2 * chem.cell_size_m)
    depth = rho.shape[1] - 2 - jnp.arange(rho.shape[1])
    ceiling = gas & (jnp.roll(rho, -1, 1) == 0)
    reference = jnp.where(ceiling, weight * depth[None, :, None], 0.0)

    def integrate(carry, row):
        load, dirty = carry
        mass, head, edit = row
        load = jnp.where(mass > 0, load + mass + head, 0.0)
        dirty = edit | ((mass > 0) & dirty)
        return (load, dirty), (load - 0.5 * mass, dirty)

    start = jnp.zeros_like(weight[:, 0]), jnp.zeros_like(gas[:, 0])
    rows = tuple(field.swapaxes(0, 1) for field in (weight, reference, changed))
    # Process several heights per GPU loop iteration while keeping the top-down sum in order.
    _, (pressure, dirty) = jax.lax.scan(integrate, start, rows, reverse=True, unroll=8)
    return pressure.swapaxes(0, 1), dirty.swapaxes(0, 1)


def enable_flow(cells: Cells, chem: Chemistry) -> FluidCells:
    """Opt a grid into the face solver before entering a fixed-shape rollout."""
    if isinstance(cells, FluidCells):
        return cells
    pressure, _ = _hydrostatic(cells, chem, jnp.ones_like(cells.material, bool))
    rest = jnp.zeros((3, *pressure.shape), jnp.float32)
    exchange = jnp.zeros_like(pressure[:, 1:])
    return FluidCells(
        **vars(cells),
        pressure_pa=pressure,
        velocity_m_s=rest,
        displacement=rest,
        exchange_m_s=exchange,
        exchange_displacement=exchange,
    )


def refresh_flow(cells, chem, changed, *, reload=None):
    """Invalidate incident faces and rebuild loaded columns after material or geometry changes."""
    if not isinstance(cells, FluidCells):
        return cells
    reset = jnp.stack([changed | jnp.roll(changed, -1, axis) for axis in range(3)])
    vertical = reset[1, :, :-1]
    pressure, dirty = _hydrostatic(cells, chem, changed if reload is None else reload)
    return cells.replace(
        velocity_m_s=jnp.where(reset, 0, cells.velocity_m_s),
        displacement=jnp.where(reset, 0, cells.displacement),
        pressure_pa=jnp.where(dirty, pressure, cells.pressure_pa),
        exchange_m_s=jnp.where(vertical, 0, cells.exchange_m_s),
        exchange_displacement=jnp.where(vertical, 0, cells.exchange_displacement),
    )


def _interface_head(cells, chem, rho):
    """A level drop balances a half-cell head. Higher connected columns can overcome it."""
    state = chem.state[cells.material]
    gas, liquid = state == GAS, state == LIQUID

    def threshold(axis):
        surface = liquid & jnp.roll(gas, -1, axis)
        if axis != 1:
            surface |= gas & jnp.roll(liquid, -1, axis)
        head = 0.5 * parcels.GRAVITY_M_S2 * chem.cell_size_m * jnp.abs(rho - jnp.roll(rho, -1, axis))
        return jnp.where(surface, head, 0)

    return jnp.stack([threshold(i) for i in range(3)])


def _predict(cells, chem, rho):
    """Smooth neighboring face speeds and damp wall slip before the pressure solve."""
    velocity = cells.velocity_m_s
    nu = chem.viscosity[cells.material] / jnp.where(rho > 0, rho, 1.0)
    weight = nu * chem.tick_s / chem.cell_size_m**2
    neighbors = jnp.zeros_like(velocity)
    walls = jnp.zeros_like(rho)
    for axis in range(3):
        for sign in (-1, 1):
            neighbors += jnp.roll(velocity, sign, axis + 1)
            walls += jnp.roll(rho == 0, sign, axis)
    shear = jnp.stack([0.5 * (weight + jnp.roll(weight, -1, i)) for i in range(3)])
    drag = chem.tick_s * (0.25 + 0.5 * walls)
    smooth = (velocity + shear * neighbors) / (1 + 6 * shear + drag)
    return smooth.at[1].add(-parcels.GRAVITY_M_S2 * chem.tick_s)


def _cycles(target, ids):
    """Keep only closed components of a graph with one outgoing edge per cell.

    After at least N hops every starting vertex reaches a cycle. Every cycle
    survives because each hop permutes its vertices. Trees feeding the cycle
    cannot overwrite the incoming parcel (test_cycle_selection).
    """
    jump = target
    for _ in range((ids.size - 1).bit_length()):
        jump = jump[jump]
    cyclic = jnp.zeros_like(ids, dtype=bool).at[jump].set(True)
    return ids.at[jnp.where(cyclic, target, ids.size)].set(ids, mode="drop")


def _spill(cells, chem, rho, velocity):
    """Convert a free edge's available drop to horizontal motion before a vertical fall."""
    state = chem.state[cells.material]
    gap = jnp.roll(state == GAS, 1, 1)
    edge = (state == LIQUID) & ~gap
    opening = (state == GAS) & gap
    mu = chem.viscosity[cells.material]
    spill = jnp.zeros_like(velocity, dtype=bool)
    for axis in (0, 2):
        forward = edge & jnp.roll(opening, -1, axis)
        backward = opening & jnp.roll(edge, -1, axis)
        neighbor = jnp.roll(rho, -1, axis)
        mass = jnp.maximum(jnp.maximum(rho, neighbor), 1e-12)
        drag = (mu + jnp.roll(mu, -1, axis)) / mass / chem.cell_size_m**2
        drive = 0.5 * parcels.GRAVITY_M_S2 * (rho - neighbor) / mass
        speed = (cells.velocity_m_s[axis] + chem.tick_s * drive) / (1 + chem.tick_s * drag)
        active = forward | backward
        velocity = velocity.at[axis].set(jnp.where(active, speed, velocity[axis]))
        spill = spill.at[axis].set((forward & (speed > 0)) | (backward & (speed < 0)))
    return velocity, spill


def _transport(cells, pending, spill, reserved, key):
    """Prefer the strongest ready outward face and use seeded draws to resolve ties."""
    shape = cells.material.shape
    ids = jnp.arange(cells.material.size)
    neighbors = parcels.face_neighbors(shape)
    outgoing = []
    for axis in range(3):
        # A spill exchanges the displaced gas across the same face. Give both
        # endpoints the same priority over bulk paths once the pair is ready.
        pair = spill[axis] & (jnp.abs(pending[axis]) >= 1)
        backward = jnp.where(pair, 2.0, -pending[axis])
        outgoing.extend((jnp.roll(backward, 1, axis), jnp.where(pair, 2.0, pending[axis])))
    score = jnp.stack(outgoing).reshape(6, -1)
    free = ~reserved.ravel()
    score = jnp.where(free & free[neighbors], score, 0.0)
    best = jnp.max(score, axis=0)
    tie = jax.random.uniform(key, score.shape)
    choice = jnp.argmax(jnp.where(score == best, tie, -1.0), axis=0)
    target = jnp.where(best >= 1, neighbors[choice, ids], ids)
    sources = _cycles(target, ids)
    return parcels.gather_parcels(cells, sources), (sources != ids).reshape(shape)


def _counterflow(cells, chem, reserved):
    """Resolve unstable vertical pairs even in a sealed column with zero net flux."""
    rho = parcels.fluid_density(cells, chem)
    lower, upper = rho[:, :-1], rho[:, 1:]
    available = ~(reserved[:, :-1] | reserved[:, 1:])
    unstable = available & (lower > 0) & (upper > lower)
    mu = chem.viscosity[cells.material]
    mass = jnp.where(upper > 0, upper, 1)
    drag = (mu[:, :-1] + mu[:, 1:]) / mass / chem.cell_size_m**2
    acceleration = parcels.GRAVITY_M_S2 * (lower - upper) / mass
    speed = (cells.exchange_m_s + chem.tick_s * acceleration) / (1 + chem.tick_s * drag)
    speed = jnp.where(unstable, speed, 0)
    pending = jnp.where(
        unstable, cells.exchange_displacement + jnp.maximum(speed * chem.tick_s / chem.cell_size_m, -1), 0
    )
    accepted = parcels.select_disjoint(pending <= -1)
    moved, changed = parcels.exchange_pairs(cells, accepted)
    return moved.replace(exchange_m_s=speed, exchange_displacement=jnp.maximum(pending, -1)), changed


def flow_pass(cells: FluidCells, chem: Chemistry, key, phase, *, iterations=16, paths=True, diffusivity_m2_s=2e-5):
    """Advance the full-grid reference. The optional switches support cost measurements."""
    powder_key, path_key, mix_key = jax.random.split(key, 3)
    shell = _shell(cells.material.shape)
    powder = move_pass(cells, chem, powder_key, phase, powders_only=True, blocked=shell)
    reserved = (powder.material != cells.material) | shell
    rho = parcels.fluid_density(cells, chem)
    predicted = _predict(cells, chem, rho)
    velocity, pressure = project_velocity(
        cells,
        chem,
        predicted,
        cells.pressure_pa,
        iterations,
        interface_pa=_interface_head(cells, chem, rho),
    )
    velocity = jnp.where(jnp.abs(velocity) < parcels.REST_M_S, 0, velocity)
    velocity, spill = _spill(cells, chem, rho, velocity)
    velocity = jnp.where(jnp.stack([shell | jnp.roll(shell, -1, i) for i in range(3)]), 0, velocity)
    delta = jnp.clip(velocity * chem.tick_s / chem.cell_size_m, -1, 1)
    pending = jnp.where(velocity == 0, 0, jnp.clip(cells.displacement + delta, -1, 1))
    result = powder.replace(pressure_pa=pressure, velocity_m_s=velocity, displacement=pending)
    result, exchanged = _counterflow(result, chem, reserved)
    reserved |= exchanged
    if paths:
        result, bulk = _transport(result, pending, spill, reserved, path_key)
        reserved |= bulk
    mixed = gas_diffusion_pass(result, chem, mix_key, diffusivity_m2_s, reserved=reserved)
    changed = (reserved & ~shell) | (mixed.material != result.material)
    reload = (mixed.material != cells.material) | (mixed.temp != cells.temp)
    return refresh_flow(mixed, chem, changed, reload=reload)
