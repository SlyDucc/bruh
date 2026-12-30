"""Relate visible cues from private memory to possible moves, calls and responses to a partner."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.voice import VECTORS, axes

FEATURES = 8
MOTION = 3 * FEATURES
SEND = 2 * FEATURES
LISTEN = 2 * VECTORS * FEATURES
WIDTH = MOTION + SEND + LISTEN


class View(NamedTuple):
    matches: Tensor
    effects: Tensor


def describe(view, energy, recent):
    """Keep the sign of the remembered effect separate from the strength of the evidence."""
    valid, offsets = view.matches.split((1, 3), -1)
    radius = offsets.square().sum(-1, keepdim=True).clamp_min(1).sqrt()
    bearings = offsets / radius
    value = (view.effects / 10).tanh()[:, None, :, None] * valid
    size = value.abs()
    near = 4 / (radius + 4)
    energy = energy.reshape(-1, 1, 1, 1)
    level = 2 * energy - 1
    terms = (value, size, value * level, value * energy.pow(8), value * near, size * near, value * level * near)
    terms = torch.cat((*terms, value * recent.reshape(-1, 1, 1, 1)), -1)
    # One large surface can span multiple sectors. Limit its gain without removing the angular information.
    terms = terms / valid.sum((1, 2), keepdim=True).clamp_min(1).sqrt()
    return terms.flatten(1, 2), bearings.flatten(1, 2)


def _movement(weights, motion, grounded, poses, terms, bearings):
    """Project displacement, orientation and height separately in the same frame as the camera."""
    slopes = (terms[:, None] * weights.reshape(-1, 3, 1, FEATURES)).sum(-1)
    travel, look, height = (slopes[..., None] * bearings[:, None]).sum(2).unbind(1)
    horizontal, facing = axes(motion).split(2)
    jump = motion[:, 3]
    ordinary, elevated = poses[..., 1], poses[..., 2]
    moved = grounded * ((1 - jump) * ordinary + jump * elevated)
    climbed = (grounded * jump - (1 - grounded)) * (ordinary + elevated)
    direction = travel[:, ::2] @ horizontal
    return moved * direction + look[:, ::2] @ facing + climbed * height[:, 1:2]


def project(weights, view, scalar, activity, motion, poses):
    """Share each observation across actions without assigning a meaning to either call."""
    move, send, listen = weights.split((MOTION, SEND, LISTEN), -1)
    terms, bearings = describe(view, scalar[:, 0], activity[:, 3])
    movement = _movement(move, motion, scalar[:, 3:4], poses, terms, bearings)
    pooled = terms.sum(1)
    calls = (send.reshape(-1, 2, FEATURES) * pooled[:, None]).sum(-1)
    gains = (listen.reshape(-1, 2, VECTORS, FEATURES) * pooled[:, None, None]).sum(-1)
    return movement, calls, gains
