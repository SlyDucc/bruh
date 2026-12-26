"""Check column motion with float32 division and separate rounding on CUDA."""

import jax
import numpy as np

from sim.fluids.parcels import GRAVITY_M_S2, REST_M_S, select_disjoint
from sim.schema.base import GAS, LIQUID


def _density(cells, chem):
    material = np.asarray(cells.material)
    state = np.asarray(chem.state)[material]
    density = np.asarray(chem.density)[material]
    kelvin = np.maximum(np.asarray(cells.temp, np.float32), -200.0) + 273.15
    return np.where(state == GAS, density * (293.15 / kelvin), np.where(state == LIQUID, density, 0.0))


def column_motion(cells, chem, flow, archived):
    """Keep the archive's pressure and replace its approximate GPU quotients in the face prediction."""
    if jax.default_backend() == "cpu":
        return archived

    rho = _density(cells, chem)
    lower, upper = rho[:, :-1], rho[:, 1:]
    unstable = (lower > 0) & (upper > lower)
    upper_density = np.where(unstable, upper, 1.0)
    spacing, dt = np.float32(chem.cell_size_m), np.float32(chem.tick_s)
    pressure = np.asarray(flow.pressure_pa)
    support = (pressure[:, :-1] - pressure[:, 1:]) / spacing
    acceleration = support / upper_density - GRAVITY_M_S2
    viscosity = np.asarray(chem.viscosity)[np.asarray(cells.material)]
    drag = (viscosity[:, :-1] + viscosity[:, 1:]) / upper_density / (spacing * spacing)
    velocity = (np.asarray(flow.velocity_m_s) + dt * acceleration) / (1.0 + dt * drag)
    velocity = np.where(unstable & (velocity < -REST_M_S), velocity, 0.0)
    delta = np.clip(velocity * dt / spacing, -1.0, 1.0)
    displacement = np.where(velocity == 0, 0.0, np.asarray(flow.displacement) + delta)

    # Each exchanged parcel clears both adjacent faces.
    accepted = np.asarray(select_disjoint(displacement <= -1.0))
    reset = accepted.copy()
    reset[:, 1:] |= accepted[:, :-1]
    reset[:, :-1] |= accepted[:, 1:]
    return archived.replace(
        velocity_m_s=np.where(reset, 0.0, velocity), displacement=np.where(reset, 0.0, displacement)
    )
