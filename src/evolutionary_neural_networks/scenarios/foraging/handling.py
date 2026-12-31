"""Remember where this body last released an item, integrating its own subsequent displacement."""

import math

import torch

from evolutionary_neural_networks.scenarios.foraging import sensor
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

CHANNELS = ("forward", "up", "right", "proximity", "recency")


def width(projected):
    return sensor.width(projected, len(CHANNELS))


def start(energy):
    """Keep a private displacement and a one-based age, reserving zero for no release."""
    return energy.new_zeros((*energy.shape, 4))


def _update(history, movement, released, offset, alive):
    prior, age = history[..., :3], history[..., 3]
    vector = torch.where(released[..., None], offset, prior - movement)
    elapsed = torch.where(released, 1.0, age + 1)
    new = torch.cat((vector, elapsed[..., None]), -1)
    return torch.where((alive & (released | (age > 0)))[..., None], new, history)


def learn(history, movement, released, offset, alive):
    """Keep the release offset through later pickups. The item may have moved since the body let go."""
    update = cuda_kernel(_update) if history.is_cuda else _update
    return update(history, movement, released, offset, alive)


def describe(history, facing, pose):
    """Rotate into the current body frame, independently of the hand's aim."""
    vector, age = history[..., :3], history[..., 3]
    heading = facing.to(history.dtype)
    if pose is not None:
        vector = vector - pose[..., :3]
        heading = heading + pose[..., 6]
    angle = heading * (math.pi / 2)
    c, s = angle.cos(), angle.sin()
    x, y, z = vector.unbind(-1)
    local = torch.stack((x * c + z * s, y, z * c - x * s), -1)
    distance = local.square().sum(-1, keepdim=True).sqrt()
    bearing = local / distance.clamp_min(1)
    # Keep the distance and time scales used for the body's other place memories.
    near = 4 / (4 + distance)
    recent = 16 / (15 + age[..., None])
    features = torch.cat((bearing, near, recent), -1)
    return torch.where(age[..., None] > 0, features, 0.0)


def _response(weights, history, facing, pose):
    return sensor.response(weights, describe(history, facing, pose))


def project(weights, history, facing, pose, params, scores):
    """Let inherited coefficients determine whether a past release affects future decisions."""
    read = cuda_kernel(_response) if history.is_cuda else _response
    return sensor.apply(read(weights, history, facing, pose), params, scores)
