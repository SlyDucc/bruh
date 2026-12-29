"""Share a body's estimates of local and held objects between interactions, calling and listening."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.actions import KINDS
from evolutionary_neural_networks.scenarios.foraging.voice import VECTORS

VERBS = KINDS - 1
FEATURES = 8
TOOLS = VERBS * 12
SEND = 2 * FEATURES
LISTEN = 2 * VECTORS * (FEATURES + 1)
WIDTH = TOOLS + SEND + LISTEN


class Changes(NamedTuple):
    interaction: Tensor
    calls: Tensor
    gains: Tensor


def _expected(field, indices, poses):
    landed = field.gather(1, indices.flatten(1)).view_as(indices)
    return (landed * poses[:, :, None, :]).sum(-1)


def _interaction(weights, scalar, held, nearby, material_state, indices, poses):
    """Let the effect learned through one action inform any other action on the same kind of object."""
    energy, loaded = scalar[:, 0], scalar[:, 8]
    state = torch.stack((torch.ones_like(energy), 2 * energy - 1, energy.pow(8)), -1)
    seen = torch.cat((state, loaded[:, None], held[:, None]), -1)
    carried = torch.cat((state * held[:, None], loaded[:, None]), -1)
    a, b, c = weights.reshape(-1, VERBS, 12).split((5, 4, 3), -1)
    direct = (a * seen[:, None]).sum(-1)
    stored = (b * carried[:, None]).sum(-1)
    holding = (c * state[:, None]).sum(-1) * loaded[:, None]
    expected = _expected(nearby, indices, poses)
    phase = _expected(material_state, indices, poses)
    scores = direct[:, None, :, None] * expected[:, :, None] + stored[:, None, :, None]
    scores = scores + holding[:, None, :, None] * phase[:, :, None]
    return torch.cat((torch.zeros_like(expected[..., :1]), scores.flatten(-2)), -1)


def scores(weights, scalar, activity, prediction, cells, indices, heard):
    """Use only sensors and earlier outcomes, without the material catalog or an agent identifier."""
    scalar = scalar.flatten(0, -2)
    tools, send, listen = weights.split((TOOLS, SEND, LISTEN), -1)
    potential = prediction.potential
    nearby, held = potential[:, :-1], potential[:, -1] * scalar[:, 8]
    interaction = _interaction(tools, scalar, held, nearby, cells[..., 3], indices, prediction.poses)
    # Two time scales of observed gains distinguish a single change from repeated success.
    strongest = nearby.topk(2, -1).values
    private = torch.cat((strongest, scalar[:, 8:9], held[:, None], activity[:, :2], activity[:, 3:]), -1)
    calls = (send.reshape(-1, 2, FEATURES) * private[:, None]).sum(-1)
    listener = torch.cat((private, heard.abs().reshape(-1, 1)), -1)
    gains = (listen.reshape(-1, 2, VECTORS, FEATURES + 1) * listener[:, None, None]).sum(-1)
    return Changes(interaction, calls, gains)
