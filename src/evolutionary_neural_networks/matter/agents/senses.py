"""Project Sim state into the spatial, body and aim inputs of a brain."""

import struct

import torch

from .._buffers import Buffers
from ..chemistry import Chemistry
from ..fields import Cells, FluidCells
from .bodies import Bodies, BodyConfig
from .los import PATCH_SIZE as PATCH_SIZE

SPATIAL_CELLS = 54
SPATIAL_CHANNELS = 10
SCALAR_INPUTS = 16
OPAQUE_THRESHOLD = 0.25


def signal_channels_for(scalar_inputs: int) -> int:
    """Read the number of vocal channels from a saved brain's scalar width."""
    return max(0, scalar_inputs - SCALAR_INPUTS - 2)


def scalar_inputs_for(cfg: BodyConfig) -> int:
    """Append one value per heard channel and two direction values when speech is enabled."""
    channels = int(cfg.signal_channels)
    return SCALAR_INPUTS + channels + 2 if channels > 0 else SCALAR_INPUTS


def material_features(chem: Chemistry) -> torch.Tensor:
    """Return normalized color, state and log density by material ID for vision ablation."""
    color = chem.color.float() * (1.0 / 255.0)
    state = chem.state.float() * (1.0 / 3.0)
    density = chem.density.float().clamp_min(0.0).log1p() * 0.1
    properties = torch.stack((state, density), dim=-1)
    return torch.cat((color, properties.expand(*color.shape[:-1], 2)), dim=-1)


def sense_all(
    cells: Cells, bodies: Bodies, chem: Chemistry, cfg: BodyConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read spatial, scalar and aim tensors of shapes `(..., A, 54, 10)`, `(..., A, S)` and `(..., A, 10)`."""
    buf = Buffers(cells.material.shape, chem, isinstance(cells, FluidCells), bodies.pos.shape[-2], cfg)
    buf.cells(cells)
    buf.bodies(bodies)
    buf.clocks()
    spatial = buf.output("spatial", (*buf.rows, SPATIAL_CELLS, SPATIAL_CHANNELS), torch.float32)
    scalar = buf.output("scalar", (*buf.rows, scalar_inputs_for(cfg)), torch.float32)
    aim = buf.output("aim", (*buf.rows, SPATIAL_CHANNELS), torch.float32)
    radius = struct.unpack("i", struct.pack("f", cfg.hearing_radius))[0]
    buf.call("observe", cfg.allow_hear, radius, cfg.vision_rays, cfg.vision_range)
    return spatial, scalar, aim
