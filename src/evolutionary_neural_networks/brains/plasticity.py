"""Shared plasticity constants and helpers for the matter-mode growing brain."""

from __future__ import annotations

import torch

# Energy change that gives M = tanh(1) when net_dE is divided by this scale.
M_SCALE = 8.0
W_MAX = 4.0
REPRODUCE_SIGNAL = 1.0  # M(t) after a birth: the largest value the energy signal can reach
INIT_WEIGHT_STD = 0.1  # spread of the starting weights in fresh genomes
RETAIN_MAX = 0.95  # largest share of a hidden neuron's last output that it keeps (time constant about 20 steps)
OJA_START = 0.1  # the Oja strength F of fresh genomes; older genomes get 0 (off)


def sigmoid(logit):
    """Expose division to Inductor so a trace decays at the same rate as in an eager step."""
    if torch.compiler.is_compiling():
        return torch.ones_like(logit) / (1.0 + torch.exp(-logit))
    return torch.sigmoid(logit)


def modulator_signal(carry: dict, obs) -> tuple[torch.Tensor, torch.Tensor]:
    """`M(t)` and the started flag: reproduce signal on birth, else `tanh(reward_delta / M_SCALE)`, zero pre-start."""
    born = obs.born.bool()
    started = carry["started"].bool()
    m = torch.where(born, REPRODUCE_SIGNAL, torch.tanh(obs.reward_delta / M_SCALE)) * started.float()
    return m, started


def decay_weights(w, decay, inherited=None):
    """Weights after one step of decay toward zero, or toward the `inherited` values when given."""
    if inherited is None:
        return (1.0 - decay) * w
    return w + decay * (inherited - w)


def _eligibility(abcde, pre, post, noise):
    """A post pre + B pre + C post + D + E noise pre, shape (n_out, n_in)."""
    a, b, c, d, e = (x[:, None] for x in abcde)
    return _eligibility_terms(a, b, c, d, e, pre[None, :], post[:, None], noise[:, None])


def _eligibility_terms(a, b, c, d, e, pre, post, noise):
    """The same sum for coefficients and signals that already broadcast against each other."""
    return a * post * pre + b * pre + c * post + d + e * noise * pre
