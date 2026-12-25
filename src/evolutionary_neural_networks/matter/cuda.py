"""Register the optional CUDA physics kernels with JAX before tracing a simulation."""

import ctypes
from pathlib import Path

import jax

_library: ctypes.CDLL | None = None


def register_cuda(path: Path) -> None:
    """Load all handlers together and retain their function pointers for the process lifetime."""
    global _library
    path = Path(path).resolve(strict=True)
    if _library is not None:
        if _library._name != str(path):
            raise ValueError("A different CUDA physics library is already registered")
        return
    library = ctypes.CDLL(str(path))
    names = ("enn_downhill", "enn_move", "enn_support", "enn_react", "enn_heat", "enn_fire", "enn_charge")
    targets = {name: getattr(library, name) for name in names}
    for name, symbol in targets.items():
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(symbol), platform="CUDA")
    _library = library
