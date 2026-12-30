"""Identify the linked simulator and start worlds on PyTorch's current device and stream."""

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks._native import function, library

from ._buffers import Buffers
from .chemistry import Chemistry
from .fields import BodyConfig, Cells, FluidCells


def cuda_available() -> bool:
    """Report whether both the simulator and PyTorch can run on CUDA."""
    return function("supports_cuda", ct.c_bool)() and torch.cuda.is_available()


def library_path() -> Path:
    return Path(library()._name).resolve()


@cache
def _library_digest() -> str:
    with library_path().open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay_settings() -> dict:
    return {
        "revision": function("source_revision", ct.c_char_p)().decode(),
        "library_sha256": _library_digest(),
        "multiply_add": "separate",
    }


def fresh_cells(shape, chem: Chemistry) -> Cells:
    key = randomness.key(0, device=chem.state.device)
    return reset(shape, chem, BodyConfig(), 1, key)[0]


def reset(shape, chem, body, count, key, spawn=None, cells=None, tick=None, flow=False, *, season_ticks=0):
    """Use the native fresh-grid, existing-grid or persistent-world reset mode."""
    if tick is not None and cells is None:
        raise ValueError("a persistent reset requires cells")
    if cells is not None:
        flow = isinstance(cells, FluidCells)
    buf = Buffers((*key.shape[:-1], *shape), chem, flow, count, body, season_ticks=season_ticks)
    grid, bodies = buf.cells(cells), buf.bodies()
    clocks = buf.clocks() if tick is None else buf.clocks(tick=buf.clock(tick))
    buf.add("seeds", key, (*buf.batch, 2), torch.int32)
    if spawn is not None:
        spawn = torch.as_tensor(spawn, dtype=torch.int32, device=buf.device)
    buf.optional("spawn_pos", spawn, (*buf.rows, 3), torch.int32)
    buf.workspace(0)
    mode = 0 if cells is None else 1 if tick is None else 2
    buf.call("reset", mode)
    return grid, bodies, *clocks
