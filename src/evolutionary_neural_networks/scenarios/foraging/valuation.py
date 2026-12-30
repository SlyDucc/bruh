"""Adjust the value of predicted interactions using the body's state and current and recent calls."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.actions import KINDS

PRIVATE = 8
SOUNDS = 4
VERBS = KINDS - 1
PERSONAL = 2 * PRIVATE
SOCIAL = SOUNDS * (2 + 2 * VERBS)
WIDTH = PERSONAL + SOCIAL


class Adjustment(NamedTuple):
    usable: Tensor
    excess: Tensor
    offsets: Tensor
    targets: Tensor

    def apply(self, available, estimated):
        """Change action scores without changing the recorded outcome or the feedback from Sim."""
        gap = estimated - available
        return available + self.usable[:, None] * available + self.excess[:, None] * gap


def project(weights, scalar, activity, history):
    """The same coefficients apply to a gain or loss from any cue and to both agents independently."""
    private, heard = weights.split((PERSONAL, SOCIAL), -1)
    body = scalar.flatten(0, -2)
    energy, health = body[:, 0], body[:, 1]
    state = torch.stack((torch.ones_like(energy), 2 * energy - 1, energy.pow(4), energy.pow(16), 1 - health), -1)
    condition = torch.cat((state, activity[:, 2:]), -1)
    adjustment = (private.reshape(-1, 2, PRIVATE) * condition[:, None]).sum(-1)
    now = history[..., -3:-2]
    sound = torch.cat((now, now.abs(), history[..., -5:-3]), -1).flatten(0, -2)
    influence = (heard.reshape(-1, 2 + 2 * VERBS, SOUNDS) * sound[:, None]).sum(-1)
    prices, offsets, targets = influence.split((2, VERBS, VERBS), -1)
    usable, excess = (adjustment + prices).split(1, -1)
    return Adjustment(usable, excess, offsets, targets)
