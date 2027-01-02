"""Remember personal releases and salient changes in energy, warmth and airflow by displacement."""

import math

import torch

from evolutionary_neural_networks.scenarios.foraging import sensor
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

CHANNELS = ("forward", "up", "right", "proximity", "recency")
EVENTS = ("energy_gain", "warming", "wind_drop")
MARKER = 5
EXTENDED = len(CHANNELS) + len(EVENTS) * (len(CHANNELS) + 1)


def width(projected):
    return sensor.width(projected, len(CHANNELS))


def widths(projected):
    return width(projected), sensor.width(projected, EXTENDED)


def extend(agent):
    """Give an existing readout neutral columns for the new memories."""
    weights = agent.handling_weights
    if weights.shape[-1] == widths(agent.brain.config.projection_width)[1]:
        return weights
    matrix = weights.reshape(-1, len(CHANNELS))
    extra = weights.new_zeros(len(matrix), EXTENDED - len(CHANNELS))
    return torch.cat((matrix, extra), -1).flatten()


def start(energy, *, extended=False):
    """Keep a private displacement and a one-based age, reserving zero for no release."""
    size = 4 + len(EVENTS) * MARKER if extended else 4
    return energy.new_zeros((*energy.shape, size))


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


def _remember(history, movement, released, offset, alive, reward, warming, wind_drop):
    release = _update(history[..., :4], movement, released, offset, alive)
    marks = history[..., 4:].reshape(*history.shape[:-1], len(EVENTS), MARKER)
    position, age, strength = marks[..., :3], marks[..., 3], marks[..., 4]
    # A remembered event loses half its salience in 320 moves. A later, stronger experience can replace it.
    faded = strength * (0.5 ** (1 / 320))
    evidence = torch.stack((reward, warming, wind_drop), -1)
    written = evidence > faded
    relative = torch.where(written[..., None], 0.0, position - movement[..., None, :])
    elapsed = torch.where(written, 1.0, age + 1)
    next_mark = torch.cat((relative, elapsed[..., None], torch.maximum(evidence, faded)[..., None]), -1)
    valid = alive[..., None] & (written | (age > 0))
    markers = torch.where(valid[..., None], next_mark, marks)
    return torch.cat((release, markers.flatten(-2)), -1)


def remember(state, after, event):
    """Use only the body's own observations and the target of a successful release."""
    before, body = state.bodies, after.bodies
    history = state.brain_carry["handling"]
    offset = torch.stack(event[2:5], -1) - body.pos
    args = history, body.pos - before.pos, event[1], offset, before.alive
    if history.shape[-1] == 4:
        return learn(*args)
    wind_drop = torch.zeros_like(body.energy)
    if "wind" in state.brain_carry:
        wind_drop = state.brain_carry["wind"][..., 2] - after.brain_carry["wind"][..., 2]
    update = cuda_kernel(_remember) if history.is_cuda else _remember
    return update(*args, after.last_reward_delta, body.body_temp - before.body_temp, wind_drop)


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


def features(history, facing, pose):
    release = describe(history[..., :4], facing, pose)
    if history.shape[-1] == 4:
        return release
    marks = history[..., 4:].reshape(*history.shape[:-1], len(EVENTS), MARKER)
    relative = describe(marks, facing[..., None], None if pose is None else pose[..., None, :])
    recall = torch.cat((relative, marks[..., 4:5].tanh()), -1)
    return torch.cat((release, recall.flatten(-2)), -1)


def _response(weights, history, facing, pose):
    return sensor.response(weights, features(history, facing, pose))


def project(weights, history, facing, pose, params, scores):
    """Let inherited coefficients determine whether a past release affects future decisions."""
    read = cuda_kernel(_response) if history.is_cuda else _response
    return sensor.apply(read(weights, history, facing, pose), params, scores)
