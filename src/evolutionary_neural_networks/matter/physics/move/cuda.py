"""Run the opt-in CUDA movement kernels with the reference catalog, random draws and payload exchange."""

import ctypes
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ...cells import Cells, block_offset, effective_density
from ...chemistry import Chemistry
from . import DROP_REACH, _downhill, downhill_weights, exchange_payload, movement_draws

_library: ctypes.CDLL | None = None


def register_cuda(path: Path) -> None:
    """Register one library before tracing and keep its handler pointers alive."""
    global _library
    path = Path(path).resolve(strict=True)
    if _library is not None:
        if _library._name != str(path):
            raise ValueError("A different CUDA movement library is already registered")
        return
    library = ctypes.CDLL(str(path))
    targets = {"enn_downhill": library.enn_downhill, "enn_move": library.enn_move}
    for name, symbol in targets.items():
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(symbol), platform="CUDA")
    _library = library


def cuda_downhill(weights, phase, reach):
    """Compute both downhill bits in shared memory for one horizontal plane per block."""
    call = jax.ffi.ffi_call("enn_downhill", jax.ShapeDtypeStruct.like(weights), vmap_method="broadcast_all")
    return call(weights, jnp.asarray(phase, jnp.int32), reach=np.int32(reach))


def cuda_move_pass(cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array) -> Cells:
    """Use CUDA for the block permutation and for the downhill search on planes that fit one block."""
    if _library is None:
        raise RuntimeError("Call register_cuda(path) before selecting CUDA movement")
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
