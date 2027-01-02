"""Read the forward RGB-D camera through filters and optional color cues per agent."""

from functools import cache

import numpy as np
import torch

from evolutionary_neural_networks.sim_adapter._buffers import Buffers
from evolutionary_neural_networks.sim_adapter.agents.textures import SIDE as FACE_SIDE
from evolutionary_neural_networks.sim_adapter.agents.textures import atlas
from evolutionary_neural_networks.sim_adapter.fields import POSE_WIDTH, FluidCells

SIDE = 129
SECTORS = 3
FILTERS = 8
CUES = 2
GRID = 8
_FACE_LEVELS = (FACE_SIDE, 8, 4, 2)
_FACE_BYTES = sum(side * side for side in _FACE_LEVELS)


@cache
def _directions(device):
    """Sample pixel centers from −90° to 90° on both axes, in sector, row, column order."""
    angles = ((np.arange(SIDE) + 0.5) / SIDE - 0.5) * np.pi
    yaw, pitch = np.meshgrid(angles, -angles)
    rays = np.stack((np.cos(yaw) * np.cos(pitch), np.sin(pitch), np.sin(yaw) * np.cos(pitch)), axis=-1)
    sectors = rays.reshape(SIDE, SECTORS, SIDE // SECTORS, 3).swapaxes(0, 1)
    return torch.tensor(sectors.copy(), dtype=torch.float32, device=device)


@cache
def _textures(names: tuple[str, ...], device: torch.device) -> torch.Tensor:
    """Pack successively smaller faces together once per device for the ray tracer."""
    faces = atlas(names)
    levels = []
    for side in _FACE_LEVELS:
        block = FACE_SIDE // side
        pooled = faces.reshape(len(names), side, block, side, block).mean(axis=(2, 4))
        levels.append(pooled.round().reshape(len(names), -1))
    return torch.tensor(np.concatenate(levels, axis=1), device=device, dtype=torch.uint8)


def _camera_buffers(
    cells, bodies, chem, body, filters: torch.Tensor, grid: bool, textures: bool
) -> tuple[Buffers, torch.Tensor]:
    buf = Buffers(cells.material.shape, chem, isinstance(cells, FluidCells), bodies.pos.shape[-2], body)
    buf.cells(cells)
    buf.bodies(bodies)
    buf.clocks()
    buf.add("camera rays", _directions(buf.device), (SECTORS, SIDE, SIDE // SECTORS, 3), torch.float32)
    buf.add("camera filters", filters, (*buf.rows, FILTERS, 5), torch.float32)
    width = SECTORS * FILTERS * 4 + (GRID * GRID * 4 if grid else 0)
    result = buf.output("camera features", (*buf.rows, width), torch.float32)
    if grid:
        buf.output("camera pixels", (*buf.rows, SIDE, SIDE, 4), torch.uint8)
        if textures:
            faces = _textures(chem.names, buf.device)
            buf.add("camera textures", faces, (len(chem.names), _FACE_BYTES), torch.uint8)
    return buf, result


def _encode(buf, bodies, grid, textures, *, query):
    if bodies.pose is not None:
        buf.add("camera pose", bodies.pose, (*buf.rows, POSE_WIDTH), torch.float32)
    if not grid:
        buf.call("camera_query" if query else "camera")
        return
    try:
        buf.call("camera_textured" if textures else "camera_grid", int(query))
    except AttributeError as exc:
        raise RuntimeError(
            "The camera grid needs updated native bindings. Rebuild bruh or check BRUH_LIBRARY."
        ) from exc


def camera_features(cells, bodies, chem, body, filters: torch.Tensor, *, grid=False, textures=True) -> torch.Tensor:
    """Return color peaks and optional (x edge, y edge, contrast, depth) tiles with block textures by default."""
    buf, result = _camera_buffers(cells, bodies, chem, body, filters, grid, textures)
    _encode(buf, bodies, grid, textures, query=False)
    return result


def camera_query(
    cells, bodies, chem, body, filters: torch.Tensor, cues: torch.Tensor, *, grid=False, textures=True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return camera features and the nearest visible hit for each sector and color cue.

    Supply two RGB triples per body, each divided by its largest channel. A zero triple disables a cue.
    Each match gives [valid, forward, up, right] in cell offsets, with four zeros for a miss.
    """
    buf, features = _camera_buffers(cells, bodies, chem, body, filters, grid, textures)
    buf.add("camera cues", cues, (*buf.rows, CUES, 3), torch.float32)
    matches = buf.output("camera matches", (*buf.rows, SECTORS, CUES, 4), torch.float32)
    _encode(buf, bodies, grid, textures, query=True)
    return features, matches
