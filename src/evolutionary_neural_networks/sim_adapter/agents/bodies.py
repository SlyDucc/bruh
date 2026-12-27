"""Describe agent state and query placement masks for Sim clients."""

import torch

from .._buffers import Buffers
from ..chemistry import GAS, LIQUID, Chemistry
from ..fields import Bodies, BodyConfig, Cells, signal_array, signal_width

__all__ = [
    "Bodies",
    "BodyConfig",
    "signal_width",
    "signal_array",
    "is_passable",
    "compute_grounded",
    "occupancy_mask",
]


def is_passable(material: torch.Tensor, chem: Chemistry) -> torch.Tensor:
    """Return a mask of liquid and gas cells suitable for placing bodies."""
    state = chem.state[material.long()]
    return (state == LIQUID) | (state == GAS)


def _sites(pos: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    x, y, z = pos.long().unbind(-1)
    return (x * shape[-2] + y) * shape[-1] + z


def occupancy_mask(bodies: Bodies, shape: tuple[int, ...]) -> torch.Tensor:
    """Mark cells occupied by at least one living body, keeping separate worlds independent."""
    grid = (*bodies.pos.shape[:-2], *shape[-3:])
    occupied = torch.zeros(grid, dtype=torch.int32, device=bodies.pos.device)
    occupied.flatten(-3).scatter_reduce_(-1, _sites(bodies.pos, shape), bodies.alive.int(), reduce="amax")
    return occupied.bool()


def compute_grounded(bodies: Bodies, cells: Cells, chem: Chemistry) -> torch.Tensor:
    """Refresh grounding after edits. Positions outside the grid return False."""
    buf = Buffers(cells.material.shape, chem, agents=bodies.pos.shape[-2])
    buf.add("material", cells.material, buf.shape, torch.uint8)
    buf.add("pos", bodies.pos, (*buf.rows, 3), torch.int32)
    buf.add("alive", bodies.alive, buf.rows, torch.bool)
    grounded = buf.output("grounded", buf.rows, torch.bool)
    buf.call("feedback", -2)
    return grounded
