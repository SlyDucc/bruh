"""Describe agent state and query placement masks for Sim clients."""

import torch

from .._buffers import Buffers
from ..chemistry import GAS, LIQUID, Chemistry
from ..fields import BODY_HEIGHT, BODY_RADIUS, POSE_WIDTH, Bodies, BodyConfig, Cells, signal_array, signal_width

__all__ = [
    "Bodies",
    "BodyConfig",
    "signal_width",
    "signal_array",
    "is_passable",
    "compute_grounded",
    "occupancy_mask",
    "occupied_sites",
]


def is_passable(material: torch.Tensor, chem: Chemistry) -> torch.Tensor:
    """Return a mask of liquid and gas cells suitable for placing bodies."""
    state = chem.state[material.long()]
    return (state == LIQUID) | (state == GAS)


def _sites(pos: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    x, y, z = pos.long().unbind(-1)
    return (x * shape[-2] + y) * shape[-1] + z


def occupancy_mask(bodies: Bodies, shape: tuple[int, ...]) -> torch.Tensor:
    """Mark the reference cell of each living body, keeping separate worlds independent."""
    grid = (*bodies.pos.shape[:-2], *shape[-3:])
    occupied = torch.zeros(grid, dtype=torch.int32, device=bodies.pos.device)
    occupied.flatten(-3).scatter_reduce_(-1, _sites(bodies.pos, shape), bodies.alive.int(), reduce="amax")
    return occupied.bool()


def occupied_sites(bodies: Bodies, sites: torch.Tensor, shape: tuple[int, ...], *, legacy_cells=False) -> torch.Tensor:
    """Test candidate flat sites against the bodies before a scheduled material addition."""
    if bodies.pose is None or legacy_cells:
        return (sites[..., None] == _sites(bodies.pos, shape).unsqueeze(-2)).any(-1)
    _, height, side = shape[-3:]
    x, y, z = bodies.pos.unsqueeze(-3).unbind(-1)
    dx, dy, dz = bodies.pose[..., :3].unsqueeze(-3).unbind(-1)
    sites = sites[..., None]
    # Subtract integer cell coordinates first so contact at the rim is independent of world size.
    rx = ((x - sites // (height * side) + dx).abs() - 0.5).clamp_min(0)
    rz = ((z - sites % side + dz).abs() - 0.5).clamp_min(0)
    feet = y - sites // side % height + dy
    ry = torch.maximum(feet + BODY_RADIUS - 1, BODY_RADIUS - BODY_HEIGHT - feet).clamp_min(0)
    overlap = rx.square() + ry.square() + rz.square() < BODY_RADIUS**2 - 1e-6
    return (overlap & bodies.alive.unsqueeze(-2)).any(-1)


def compute_grounded(bodies: Bodies, cells: Cells, chem: Chemistry) -> torch.Tensor:
    """Refresh grounding after edits. Positions outside the grid return False."""
    buf = Buffers(cells.material.shape, chem, agents=bodies.pos.shape[-2])
    buf.add("material", cells.material, buf.shape, torch.uint8)
    buf.add("pos", bodies.pos, (*buf.rows, 3), torch.int32)
    buf.add("alive", bodies.alive, buf.rows, torch.bool)
    grounded = buf.output("grounded", buf.rows, torch.bool)
    if bodies.pose is not None:
        buf.add("pose", bodies.pose, (*buf.rows, POSE_WIDTH), torch.float32)
    buf.call("feedback", -2)
    return grounded
