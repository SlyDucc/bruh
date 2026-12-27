"""Describe agent state and compute placement masks and learning feedback for Sim clients."""

import torch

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
    "learning_signal",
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
    """Refresh grounding after a scenario or viewer places a body or edits the grid."""
    material = cells.material
    sites = _sites(bodies.pos, material.shape)
    y = bodies.pos[..., 1]
    below = torch.where(y > 0, sites - material.shape[-1], sites)
    grid = material.flatten(-3)
    in_liquid = chem.state[grid.gather(-1, sites).long()] == LIQUID
    blocked = ~is_passable(grid.gather(-1, below), chem)
    occupied = occupancy_mask(bodies, material.shape).flatten(-3).gather(-1, below)
    return (y <= 1) | in_liquid | blocked | occupied


def learning_signal(
    alive: torch.Tensor,
    energy: torch.Tensor,
    health: torch.Tensor,
    energy_before: torch.Tensor,
    health_before: torch.Tensor,
    expected_step_cost: torch.Tensor,
    cfg: BodyConfig,
) -> torch.Tensor:
    """Reward net energy and health changes after adding back expected action costs."""
    net = (energy - energy_before) + expected_step_cost
    delta_health = health - health_before
    return torch.where(alive, net + cfg.health_m_weight * delta_health, 0.0).float()
