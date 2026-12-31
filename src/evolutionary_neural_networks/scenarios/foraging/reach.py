"""Learn how often a movement ends in each possible pose from sensed obstacles and actual displacements."""

import torch

from evolutionary_neural_networks.scenarios.foraging.actions import NEAR, POSES
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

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


def cell(offset, facing):
    """Express the executed reach in the integer body frame used to sample the local patch."""
    x, y, z = offset.reshape(-1, 3).unbind(-1)
    axis = facing.flatten()
    along_z = (axis & 1) != 0
    sign = torch.where(axis < 2, 1, -1)
    forward = sign * torch.where(along_z, z, x)
    side = sign * torch.where(along_z, -x, z)
    inside = (forward >= 0) & (forward <= 1) & (y.abs() <= 1) & (side.abs() <= 1)
    index = 9 * forward + 3 * (y + 1) + side + 1
    return torch.where(inside, index, NEAR).long()


def observed(patch, offset, facing):
    """Read only what this actor sensed before moving, with a zero cue for an unobserved location."""
    index = cell(offset, facing)
    lookup = index.clamp_max(NEAR - 1)[:, None, None].expand(-1, 1, patch.shape[-1])
    sample = patch.gather(1, lookup).squeeze(1)
    return torch.where((index < NEAR)[:, None], sample, 0.0)


def _contact(patch, origin, facing, destination):
    return observed(patch, torch.stack(destination, -1) - origin, facing)


def contact(patch, origin, facing, destination):
    """Fuse the integer coordinate conversion and sample into one operation on GPU."""
    sample = cuda_kernel(_contact) if patch.is_cuda else _contact
    return sample(patch, origin, facing, destination)
