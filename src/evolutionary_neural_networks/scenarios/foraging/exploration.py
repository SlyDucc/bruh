"""Let each body vary the odds of exploring its next motion and interaction separately."""

from typing import NamedTuple

import torch
from torch import Tensor

INPUTS = 11
WIDTH = 2 * INPUTS


class Rates(NamedTuple):
    bias: Tensor
    confidence: Tensor

    def probability(self, base, head, scores):
        """Use the margin between the best two options available for this particular decision."""
        best, other = scores.topk(2, dim=-1).values.unbind(-1)
        gap = best - other
        shift = self.bias[:, head] + self.confidence[:, head] * (gap / (1 + gap))
        # Scale the odds so a zero shift preserves the original draws and either endpoint stays fixed.
        odds = base * shift.clamp(-20, 20).exp()
        return odds / (odds + (1 - base))


def project(weights, scalar, activity, heard):
    """Keep the inputs private to the acting body, including any call it can hear now."""
    body = scalar.flatten(0, -2)
    reserve, health, loaded = body[:, 0], body[:, 1], body[:, 8]
    state = torch.stack((torch.ones_like(reserve), 2 * reserve - 1, reserve.pow(8), 1 - health, loaded), -1)
    sound = heard.reshape(-1, 1)
    features = torch.cat((state, activity[:, :3], sound, sound.abs()), -1)
    matrix = weights.reshape(-1, 2, INPUTS)
    return Rates((matrix[..., :-1] * features[:, None]).sum(-1), matrix[..., -1])
