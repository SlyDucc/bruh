"""Learn how often a movement ends in each possible pose from sensed obstacles and actual displacements."""

import torch

from evolutionary_neural_networks.scenarios.foraging.actions import POSES

# Each path cell has four physical states, an obscured reading or a body. Only a climb uses all three cells.
STATES = 6
ROUTES = 4 * STATES + STATES**3


def predict(counts, cells, routes):
    """Start with equal odds for distinct poses and accumulate evidence from this agent's moves."""
    phase = (cells[..., 3] * 3).round().long()
    visible = cells[..., :5].abs().sum(-1) > 0
    sensed = torch.where(cells[..., 5] > 0, 5, torch.where(visible, phase, 4))
    kind, first, second, third = routes.unbind(-1)
    key = kind * STATES + sensed.gather(1, first)
    extra = sensed.gather(1, second) * STATES + sensed.gather(1, third) * STATES**2
    key = torch.where(kind == 4, key + extra, key)
    prior = torch.stack((torch.ones_like(kind), kind != 1, kind == 4), -1)
    visits = counts.gather(1, key[..., None].expand(-1, -1, POSES)) + prior
    return key, visits / visits.sum(-1, keepdim=True)


def pose(displacement):
    """Index the same stationary, ordinary and elevated poses as the local action table."""
    x, y, z = displacement.unbind(-1)
    horizontal = (x != 0) | (z != 0)
    return (horizontal | (y != 0)).long() + (horizontal & (y > 0)).long()


def record(counts, key, reached, alive):
    index = key * POSES + reached
    flat = counts.flatten(1)
    return flat.scatter_add(1, index[:, None], alive[:, None].float()).view_as(counts)
