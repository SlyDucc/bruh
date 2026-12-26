"""Load a CUDA build of the Sim bindings for a CPU installation."""

import ctypes
from pathlib import Path

from sim import native


def register_cuda(path: Path) -> None:
    """Register one matching library for all native GPU passes before tracing."""
    library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    if not hasattr(library, "sim_ticks_cuda"):
        raise ValueError("The selected library has no CUDA backend. Build bruh with SIM_ENABLE_CUDA=ON.")
    native.register_cuda_backend(library)
