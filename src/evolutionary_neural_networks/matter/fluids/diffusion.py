"""Exchange unlike gas parcels by random diffusion for ADR 0020."""

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.matter.cells import Cells, block_offset, from_corners
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.fluids.parcels import gather_parcels
from evolutionary_neural_networks.matter.schema.base import GAS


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

    return gather_parcels(cells, sources)
