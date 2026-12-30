"""Read the forward RGB-D camera through filters and optional color cues per agent."""

from functools import cache

import numpy as np
import torch

from .._buffers import Buffers
from ..fields import POSE_WIDTH, FluidCells

SIDE = 129
SECTORS = 3
FILTERS = 8
CUES = 2


@cache
def _directions(device):
    """Sample pixel centers from −90° to 90° on both axes, in sector, row, column order."""
    angles = ((np.arange(SIDE) + 0.5) / SIDE - 0.5) * np.pi
    yaw, pitch = np.meshgrid(angles, -angles)
    rays = np.stack((np.cos(yaw) * np.cos(pitch), np.sin(pitch), np.sin(yaw) * np.cos(pitch)), axis=-1)
    sectors = rays.reshape(SIDE, SECTORS, SIDE // SECTORS, 3).swapaxes(0, 1)
    return torch.tensor(sectors.copy(), dtype=torch.float32, device=device)


def _camera_buffers(cells, bodies, chem, body, filters: torch.Tensor) -> tuple[Buffers, torch.Tensor]:
    buf = Buffers(cells.material.shape, chem, isinstance(cells, FluidCells), bodies.pos.shape[-2], body)
    buf.cells(cells)
    buf.bodies(bodies)
    buf.clocks()
    buf.add("camera rays", _directions(buf.device), (SECTORS, SIDE, SIDE // SECTORS, 3), torch.float32)
    buf.add("camera filters", filters, (*buf.rows, FILTERS, 5), torch.float32)
    result = buf.output("camera features", (*buf.rows, SECTORS * FILTERS * 4), torch.float32)
    return buf, result


def camera_features(cells, bodies, chem, body, filters: torch.Tensor) -> torch.Tensor:
    """Return strength, weighted yaw, pitch and inverse depth for each sector and filter."""
    buf, result = _camera_buffers(cells, bodies, chem, body, filters)
    if bodies.pose is not None:
        buf.add("camera pose", bodies.pose, (*buf.rows, POSE_WIDTH), torch.float32)
    buf.call("camera")
    return result


def camera_query(
    cells, bodies, chem, body, filters: torch.Tensor, cues: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return camera features and the nearest visible hit for each sector and color cue.

    Supply two RGB triples per body, each divided by its largest channel. A zero triple disables a cue.
    Each match gives [valid, forward, up, right] in cell offsets, with four zeros for a miss.
    """
    buf, features = _camera_buffers(cells, bodies, chem, body, filters)
    buf.add("camera cues", cues, (*buf.rows, CUES, 3), torch.float32)
    matches = buf.output("camera matches", (*buf.rows, SECTORS, CUES, 4), torch.float32)
    if bodies.pose is not None:
        buf.add("camera pose", bodies.pose, (*buf.rows, POSE_WIDTH), torch.float32)
    buf.call("camera_query")
    return features, matches
