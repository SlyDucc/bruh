"""A reward memory: one plastic vector that learns in life which kinds of cell bring a gain or a loss.

It is a fast weight layer with the error-correcting update of Schlag and others (2021,
https://arxiv.org/abs/2102.11174). The update uses only signals that are present at the synapse.
"""

from __future__ import annotations

import math

import torch

from evolutionary_neural_networks import randomness

KEY_SIZE = 8  # numbers that describe one cell
WRITE_START = 0.2  # |M(t)| at which a fresh genome stores half of an outcome; about 1.6 energy
RATE_START = 2.0  # logit of the share of the error that one strong outcome corrects: 0.88


def init_memory(key, channels: int) -> dict:
    device = key.device
    return {
        "w_cue": randomness.normal(key, (KEY_SIZE, channels + 1)),
        "memory0": torch.zeros(KEY_SIZE, device=device),
        "logit_rate": torch.tensor(RATE_START, device=device),
        "log_write": torch.tensor(math.log(WRITE_START), device=device),
    }


def memory_state(device=None) -> dict:
    return {"memory": torch.zeros(KEY_SIZE, device=device), "cue": torch.zeros(KEY_SIZE, device=device)}


def update_memory(genome: dict, carry: dict, aim, m, started, writes):
    """Credit `m` to the cell that was in front one step ago, then predict `m` for the cell in front now.

    `writes` is 1, or 0 to keep the inherited memory. Returns `(prediction, state)`.
    """
    memory = torch.where(started, carry["memory"], genome["memory0"])
    # Living costs a little energy on every step. The write strength keeps that from erasing real outcomes.
    threshold_sq = torch.exp(2.0 * torch.clip(genome["log_write"], -15.0, 15.0))
    strength = m**2 / (m**2 + threshold_sq)
    error = m - memory @ carry["cue"]
    memory = memory + writes * torch.sigmoid(genome["logit_rate"]) * strength * error * carry["cue"]
    # The constant input lets evolution center the colors, which are never negative.
    cue = torch.tanh(genome["w_cue"] @ torch.cat((aim, aim.new_ones(1))) / math.sqrt(aim.numel() + 1))
    # With length 1, an update can never overshoot.
    cue = cue / torch.sqrt((cue @ cue).clamp_min(1e-6))
    return memory @ cue, {"memory": memory, "cue": cue}
