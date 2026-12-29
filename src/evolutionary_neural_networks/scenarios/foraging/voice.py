"""Combine each forager's private observations with the direction and recent history of audible calls."""

from dataclasses import dataclass

import torch
from torch import Tensor

# The same projections apply in every direction. Each signed and unsigned vector has two body-relative components.
INPUTS = 8
CONTEXT = 4
VECTORS = 4
WIDTH = 2 * INPUTS + CONTEXT * VECTORS * 2


def start(energy, *, remember=False):
    return energy.new_zeros((*energy.shape, 10 if remember else 8))


def _rotate(vectors, turn):
    """Keep old bearings in the current body frame when the agent turns."""
    forward, right = vectors.unbind(-1)
    straight = 1 - turn.abs()
    return torch.stack((forward * straight + right * turn, right * straight - forward * turn), -1)


def axes(motion):
    """Express the chosen displacement and final facing in the observer's current frame."""
    turn, forward, right, _ = motion.unbind(-1)
    straight = 1 - turn.abs()
    return torch.stack((forward * straight - right * turn, right * straight + forward * turn, straight, turn))


@dataclass(frozen=True)
class Voice:
    """Project self and partner inputs to speech, displacement and orientation scores."""

    weights: Tensor
    mode: str = "live"

    def hear(self, obs, step):
        return obs.scalar[..., -3:]

    def observe(self, obs, history, previous, alive, *, step=None):
        heard = self.hear(obs, step)
        if self.mode in ("mute", "deaf"):
            heard = torch.zeros_like(heard)
        elif self.mode == "invert":
            heard = torch.cat((-heard[..., :1], heard[..., 1:]), -1)
        elif self.mode == "reverse":
            heard = torch.cat((heard[..., :1], -heard[..., 1:]), -1)
        elif self.mode != "live":
            raise ValueError("Unknown hearing condition")
        heard = torch.where(alive[..., None], heard, 0.0)
        amplitude, bearing = heard.split([1, 2], -1)
        now = torch.stack((amplitude, amplitude.abs()), -2) * bearing[..., None, :]
        old = _rotate(history[..., 1:5].unflatten(-1, (2, 2)), previous[..., :1])
        recent = torch.lerp(old, now, 0.125)
        change = 0.875 * history[..., 0] + obs.reward_delta / 40
        features = (change[..., None], recent.flatten(-2))
        if history.shape[-1] == 10:
            # A turn changes a remembered bearing but leaves the sign and strength of a call intact.
            strength = torch.cat((amplitude, amplitude.abs()), -1)
            features += (torch.lerp(history[..., 5:7], strength, 0.125),)
        updated = torch.cat((*features, heard), -1)
        vectors = torch.cat((now, recent), -2).flatten(0, -3)
        return torch.where(alive[..., None], updated, 0.0), vectors

    def scores(self, obs, previous, history, vectors, motion, signal, *, changes=None):
        """A shared matrix can emit either sign or silence and steer relative to a call of either sign."""
        change = obs.reward_delta.flatten() / 40
        reserve = 2 * obs.scalar[..., 0].flatten() - 1
        inputs = torch.stack((torch.ones_like(change), reserve, change, history[..., 0].flatten()), -1)
        context = torch.cat((inputs, previous[..., 6:7].flatten(0, -2), history[..., -3:-2].flatten(0, -2)), -1)
        features = torch.cat((context, signal[:, 1:]), -1)
        send, response = self.weights.split((2 * INPUTS, 2 * CONTEXT * VECTORS), -1)
        calls = (send.reshape(-1, 2, INPUTS) * features[:, None, :]).sum(-1)
        gains = (response.reshape(-1, 2, VECTORS, CONTEXT) * inputs[:, None, None, :]).sum(-1)
        if changes is not None:
            calls = calls + changes.calls
            gains = gains + changes.gains
        direction = (gains[..., None] * vectors[:, None]).sum(-2)
        correction = direction.flatten(1) @ axes(motion)
        return correction, torch.cat((torch.zeros_like(calls[:, :1]), calls), -1)
