"""Relate personal energy changes to places by integrating each body's actual horizontal displacement."""

import torch

from evolutionary_neural_networks.scenarios.foraging.voice import axes

SLOTS = 12
FEATURES = 8
WIDTH = 2 * FEATURES
SCALES = (0.7, 0.4, 0.6, 0.6, 0.6, 0.6, 0.6, 0.5) * 2


def start(energy):
    """Start without a known place, using the same leading axis as other per-body memories."""
    return energy.new_zeros(energy.numel(), SLOTS, 4)


def learn(history, displacement, reward, alive):
    """Move remembered offsets with the body and retain salient outcomes without reading the world map."""
    vector, value, elapsed = history.split((2, 1, 1), dim=-1)
    offset = vector - displacement.reshape(-1, 3)[:, None, ::2]
    age = elapsed + 1
    sample = (reward.reshape(-1, 1) / 10).tanh()
    # A routine step in the same column should not immediately erase an important earlier outcome.
    strength = value.abs().squeeze(-1) / (1 + age.squeeze(-1) / 64)
    here = (offset == 0).all(-1) & (value.squeeze(-1) != 0)
    priority = torch.where(here, -1.0, strength)
    slot = priority.argmin(-1, keepdim=True)
    replace = (sample.abs() >= strength.gather(1, slot)) & (sample != 0)
    write = (torch.arange(SLOTS, device=history.device) == slot) & replace
    remembered = torch.where(value != 0, torch.cat((offset, value, age), -1), 0.0)
    event = torch.cat((history.new_zeros(len(history), 2), sample, torch.zeros_like(sample)), -1)
    updated = torch.where(write[..., None], event[:, None], remembered)
    return torch.where(alive.reshape(-1, 1, 1), updated, history)


def describe(history, scalar):
    """Express past outcomes in the current frame using the body's compass and reserve."""
    x, z, value, age = history.unbind(-1)
    fx = (scalar[:, 4] - scalar[:, 6])[:, None]
    fz = (scalar[:, 5] - scalar[:, 7])[:, None]
    distance = (x.square() + z.square()).sqrt()
    vectors = torch.stack((x * fx + z * fz, z * fx - x * fz), -1) / distance.clamp_min(1)[..., None]
    level = 2 * scalar[:, :1] - 1
    near = 4 / (distance + 4)
    recent = 16 / (age + 16)
    older = age / (age + 256)
    terms = (value, value.abs(), value * level, value * near, value * recent, value * older)
    terms = torch.stack((*terms, value * older * level, value * near * recent), -1)
    return terms / value.square().sum(-1, keepdim=True).clamp_min(1).sqrt()[..., None], vectors


def project(weights, history, scalar, motion):
    """Let separate learned coefficients change motion and orientation in either direction."""
    terms, vectors = describe(history, scalar.reshape(-1, scalar.shape[-1]))
    scores = (terms[:, None] * weights.reshape(-1, 2, 1, FEATURES)).sum(-1)
    travel, look = (scores[..., None] * vectors[:, None]).sum(2).unbind(1)
    movement, facing = axes(motion).split(2)
    return travel @ movement + look @ facing
