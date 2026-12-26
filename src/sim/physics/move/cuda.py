"""Expose CUDA movement and a separate downhill mask for diagnostics."""

import jax
import jax.numpy as jnp
import numpy as np

from sim.cells import Cells
from sim.cells import block_offset as block_offset
from sim.cells import effective_density as effective_density
from sim.chemistry import Chemistry
from sim.physics.move import downhill_weights as downhill_weights
from sim.physics.move import exchange_payload as exchange_payload
from sim.physics.move import move_pass
from sim.physics.move import movement_draws as movement_draws


def cuda_downhill(weights, phase, reach):
    """Compute both downhill bits on a plane or on overlapping tiles."""
    call = jax.ffi.ffi_call("enn_downhill", jax.ShapeDtypeStruct.like(weights), vmap_method="broadcast_all")
    return call(weights, jnp.asarray(phase, jnp.int32), reach=np.int32(reach))


def cuda_move_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Let the native scheduler handle movement, including large tiled planes."""
    return move_pass(cells, chem, key, phase)


cuda_move_pass._is_move_pass = True  # ty: ignore[missing-attribute]
