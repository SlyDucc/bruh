"""Read floor masks at agent positions for task scoring."""

import torch

__all__ = ["mask_at"]


def mask_at(mask: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Read a floor mask at each agent's coordinates within its own world."""
    width, depth = mask.shape[-2:]
    index = x.long().clamp(0, width - 1) * depth + z.long().clamp(0, depth - 1)
    return mask.flatten(-2).gather(-1, index)
