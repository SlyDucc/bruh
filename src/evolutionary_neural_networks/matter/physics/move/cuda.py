"""Run the opt-in CUDA movement kernels with the reference catalog, random draws and payload exchange."""

import jax
import jax.numpy as jnp
import numpy as np

from ...cells import Cells, block_offset, effective_density
from ...chemistry import Chemistry
from . import DROP_REACH, _downhill, downhill_weights, exchange_payload, movement_draws


def cuda_downhill(weights, phase, reach):
    """Compute both downhill bits in shared memory for one horizontal plane per block."""
    call = jax.ffi.ffi_call("enn_downhill", jax.ShapeDtypeStruct.like(weights), vmap_method="broadcast_all")
    return call(weights, jnp.asarray(phase, jnp.int32), reach=np.int32(reach))


def cuda_move_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use CUDA for the block permutation and for the downhill search on planes that fit one block."""
    shape = cells.material.shape
    phase = jnp.asarray(phase, jnp.int32)
    if shape[0] * shape[2] <= 1024:
        downhill = cuda_downhill(downhill_weights(cells, chem), phase, DROP_REACH)
    else:
        downhill = _downhill(cells, chem, block_offset(phase))

    mirrors, draws = movement_draws(key, tuple(n // 2 for n in shape))
    call = jax.ffi.ffi_call("enn_move", jax.ShapeDtypeStruct(shape, jnp.int32), vmap_method="broadcast_all")
    material = cells.material
    sources = call(
        material,
        chem.state[material],
        effective_density(chem, material, cells.temp),
        chem.spread_chance[material],
        downhill,
        mirrors.astype(jnp.uint8),
        draws,
        phase,
    )
    return exchange_payload(cells, sources)


cuda_move_pass._is_move_pass = True  # ty: ignore[missing-attribute]
