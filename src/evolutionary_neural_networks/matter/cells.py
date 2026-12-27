"""Describe the PyTorch storage for Sim worlds and prepare seeded scenario layouts."""

from dataclasses import dataclass

import torch

from evolutionary_neural_networks import randomness

from .chemistry import Chemistry
from .fields import Cells, FluidCells
from .native import fresh_cells

__all__ = ["Cells", "FluidCells", "Config", "initial_cells", "stagger_ages"]


@dataclass(frozen=True)
class Config:
    """Grid dimensions in x, y, z order with the vertical axis in the middle."""

    size_x: int
    size_y: int
    size_z: int
    cell_size_m: float = 0.25
    tick_s: float = 0.05

    def __post_init__(self) -> None:
        for name, size in zip(("size_x", "size_y", "size_z"), self.shape, strict=True):
            if size < 4 or size % 2:
                raise ValueError(f"{name} must be even and at least 4, got {size}")

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.size_x, self.size_y, self.size_z


def initial_cells(config: Config, chem: Chemistry) -> Cells:
    """Ask Sim to initialize the shell, temperatures and interior."""
    return fresh_cells(config.shape, chem)


def stagger_ages(cells: Cells, chem: Chemistry, seed: int, max_fraction: float = 0.80) -> Cells:
    """Stagger initial ages so an ecosystem does not start with a synchronized cohort."""
    key = randomness.fold_in(randomness.key(seed, device=cells.material.device), 0x5A17)
    limits = (chem.max_age[cells.material.long()].float() * max_fraction).floor().clamp_min(0)
    age = randomness.uniform(key, cells.material.shape) * limits
    return cells.replace(age=age.to(torch.uint8))
