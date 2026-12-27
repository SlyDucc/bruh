"""Load the packaged Sim adapter and dispatch on the calling PyTorch stream."""

import ctypes
import os
from functools import cache
from importlib.util import find_spec

import torch


@cache
def library() -> ctypes.CDLL:
    path = os.environ.get("BRUH_LIBRARY")
    if not path:
        spec = find_spec("evolutionary_neural_networks._bruh")
        if not spec or not spec.origin:
            raise ImportError("Missing Sim adapter. Install bruh with a C++20 compiler and CMake.")
        path = spec.origin
    return ctypes.CDLL(path)


@cache
def function(name, result, *argtypes):
    call = getattr(library(), name)
    call.restype = result
    call.argtypes = list(argtypes)
    return call


def dispatch(call, device: torch.device, *args) -> None:
    """Enqueue device work on the stream that owns all input and output tensors."""
    if device.type == "cpu":
        error = call(False, None, *args)
    elif device.type == "cuda":
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device)
            error = call(True, stream.cuda_stream, *args)
    else:
        raise ValueError(f"Sim requires CPU or CUDA tensors, got {device}")
    if error:
        raise RuntimeError(error.decode())
