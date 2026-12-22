"""Share fluid density, neighbor lookup and whole-parcel moves between the ADR 0020 models."""

from functools import cache

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import effective_density
from evolutionary_neural_networks.matter.schema.base import GAS, LIQUID

GRAVITY_M_S2 = 9.81
REST_M_S = 1e-5


def fluid_density(cells, chem):
    state = chem.state[cells.material]
    fluid = (state == LIQUID) | (state == GAS)
    return jnp.where(fluid, effective_density(chem, cells.material, cells.temp), 0.0)


@cache
def face_neighbors(shape):
    """Use a self edge at the boundary so a search cannot cross the shell."""
    grid_size = shape[0] * shape[1] * shape[2]
    with jax.ensure_compile_time_eval():  # A cached tracer would leak into later traces.
        grid = jnp.arange(grid_size).reshape(shape)
        adjacent = []
        for axis in range(3):
            for offset in (-1, 1):
                index = jnp.arange(shape[axis]) + offset
                adjacent.append(jnp.take(grid, index, axis=axis, mode="clip"))
        return jnp.stack(adjacent).reshape(6, grid_size)


def select_disjoint(ready):
    """Give the lower face priority when two transfers need the same parcel (test_movement_proofs.py)."""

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


def exchange_pairs(cells, accepted):
    below = jnp.pad(accepted, ((0, 0), (1, 0), (0, 0)))
    above = jnp.pad(accepted, ((0, 0), (0, 1), (0, 0)))
    source = jnp.arange(cells.material.shape[1])[None, :, None] + above - below

    def carry(field):
        return jnp.take_along_axis(field, source, axis=1)

    return _transport(cells, carry), below | above


def gather_parcels(cells, sources):
    def carry(field):
        return field.ravel()[sources].reshape(field.shape)

    return _transport(cells, carry)
