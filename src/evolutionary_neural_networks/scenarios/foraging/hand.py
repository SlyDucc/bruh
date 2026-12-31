"""Align a continuous hand ray with its requested neighboring cell from the current body pose."""

import math

import torch

from evolutionary_neural_networks.scenarios.foraging.actions import KINDS
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel
from evolutionary_neural_networks.sim_adapter.fields import BODY_HEIGHT

WIDTH = KINDS - 1


def _direction(base, facing, pose):
    # In the translated command, only the two vertical neighbors have a full pitch.
    turn = base[..., 0] + base[..., 5]
    pitch = base[..., 4]
    planar = pitch.abs() < 1
    forward = planar * (1 - turn.abs())
    right = planar * turn * (2 - turn.abs())
    x, y, z = pose[..., :3].unbind(-1)
    c, s = facing[..., 0] - facing[..., 2], facing[..., 1] - facing[..., 3]
    delta = torch.stack(
        (forward - (c * x + s * z), pitch.sign() - y + (1 - BODY_HEIGHT) / 2, right - (c * z - s * x)), -1
    )
    # A short reach can graze a corner even when a ray toward the far center stops in another cell.
    near = delta - delta.clamp(-0.5, 0.5)
    dx, dy, dz = torch.where(near.square().sum(-1, keepdim=True) > 1e-12, near, delta).unbind(-1)
    radius = (dx.square() + dz.square()).sqrt()
    elevation = torch.atan2(dy, radius) * (2 / math.pi)
    bearing = torch.atan2(dz, dx) * (2 / math.pi)
    return elevation, bearing, radius


def _blend(motor, heading, amount, direction):
    elevation, bearing, radius = direction
    relative = (bearing - (heading + motor[..., 0]) + 2).remainder(4) - 2
    # Purely vertical reach does not define a yaw. Avoid an unrelated sweep at partial strength.
    yaw = torch.where(radius > 0, relative.clamp(-1, 1), motor[..., 5])
    target = torch.stack((elevation.clamp(-1, 1), yaw), -1)
    angles = torch.lerp(motor[..., 4:6], target, amount)
    return torch.cat((motor[..., :4], angles, motor[..., 6:]), -1)


def _align(weights, scalar, pose, base, command, center, controls):
    verbs = command[..., -WIDTH:]
    rows = weights.reshape(-1, WIDTH).expand(verbs.numel() // WIDTH, -1).reshape_as(verbs)
    amount = (rows * verbs).sum(-1, keepdim=True).clamp(0, 1)
    direction = _direction(base, scalar[..., 4:8], pose)
    args = pose[..., 6], amount, direction
    return _blend(center, *args), _blend(controls, *args)


def align(weights, scalar, pose, base, command, center, controls):
    """Use a separate inherited fraction per active verb. Zero keeps the existing steering and motor credit."""
    project = cuda_kernel(_align) if weights.is_cuda else _align
    return project(weights, scalar, pose, base, command, center, controls)
