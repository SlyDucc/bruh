"""Allocate optional flow fields and tell Sim which cells a scene edit changed."""

import torch

from evolutionary_neural_networks import randomness

from .cells import Cells, FluidCells
from .chemistry import Chemistry
from .step import _advance


def enable_flow(cells: Cells, chem: Chemistry) -> FluidCells:
    if isinstance(cells, FluidCells):
        return cells
    *batch, x, y, z = cells.material.shape
    pressure = torch.zeros_like(cells.material, dtype=torch.float32)
    faces = pressure.new_zeros((*batch, 3, x, y, z))
    vertical = pressure.new_zeros((*batch, x, y - 1, z))
    world = FluidCells(
        **vars(cells),
        pressure_pa=pressure,
        velocity_m_s=faces,
        displacement=faces.clone(),
        exchange_m_s=vertical,
        exchange_displacement=vertical.clone(),
    )
    return refresh_flow(world, chem, None)


def refresh_flow(cells, chem, changed, *, reload=None):
    if not isinstance(cells, FluidCells):
        return cells
    key = randomness.key(0, device=cells.material.device)
    return _advance(cells, chem, key, 0, 1, ("refresh",), direct=True, changed=changed, reload=reload)
