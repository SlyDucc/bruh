"""Shared square-grid rotation, validation, and cell-building helpers for rotated scenario tasks."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry

__all__ = ["cells_from_material", "mask_at", "rot_point", "rotate_grid", "rotate_mask", "validate_square_side"]


def rot_point(x: int, z: int, side: int, n: int) -> tuple[int, int]:
    """Rotate `(x, z)` in an `n` by `n` square by `side` quarter turns."""
    if side == 0:
        return x, z
    if side == 1:
        return n - 1 - x, n - 1 - z
    if side == 2:
        return n - 1 - z, x
    return z, n - 1 - x


def _rot_xz(side: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return rotated coordinates for every canonical `(x, z)` cell."""
    xs, zs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    if side == 0:
        xp, zp = xs, zs
    elif side == 1:
        xp, zp = n - 1 - xs, n - 1 - zs
    elif side == 2:
        xp, zp = n - 1 - zs, xs
    else:
        xp, zp = zs, n - 1 - xs
    return xp.astype(np.intp), zp.astype(np.intp)


def rotate_grid(material: np.ndarray, side: int) -> np.ndarray:
    """Rotate an `(X, Y, Z)` material array in the `(x, z)` plane by `side`."""
    if side == 0:
        return material.copy()
    xp, zp = _rot_xz(side, material.shape[0])
    y_index = np.arange(material.shape[1])[None, :, None]
    rotated = np.empty_like(material)
    rotated[xp[:, None, :], y_index, zp[:, None, :]] = material
    return rotated


def rotate_mask(mask: np.ndarray, side: int) -> np.ndarray:
    """Rotate an `(X, Z)` boolean mask by `side` quarter turns."""
    if side == 0:
        return mask.copy()
    xp, zp = _rot_xz(side, mask.shape[0])
    rotated = np.zeros_like(mask)
    rotated[xp, zp] = mask
    return rotated


def validate_square_side(grid: Config, task: str, min_side: int, min_y: int) -> None:
    """Raise `ValueError` unless `grid` is square and at least `min_side` by `min_y` by `min_side`."""
    if grid.size_x != grid.size_z:
        raise ValueError(f"{task} rotation needs a square grid, got {grid.size_x} by {grid.size_z}")
    if grid.size_x < min_side or grid.size_y < min_y:
        raise ValueError(f"{task} needs a grid of at least {min_side} by {min_y} by {min_side}, got {grid}")


def cells_from_material(base: Cells, chem: Chemistry, material: np.ndarray) -> Cells:
    """Return `base` cells holding `material` with per-material start temperatures."""
    ids = torch.as_tensor(material, dtype=torch.uint8, device=base.material.device)
    temp = chem.start_temp[ids.long()].to(base.temp.dtype)
    return base.replace(material=ids, temp=temp)


def mask_at(mask: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Read a floor mask at each agent's coordinates within its own world."""
    width, depth = mask.shape[-2:]
    index = x.long().clamp(0, width - 1) * depth + z.long().clamp(0, depth - 1)
    return mask.flatten(-2).gather(-1, index)
