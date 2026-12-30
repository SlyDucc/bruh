"""Learn individual links from local sensations to body readings with a centered Hebbian rule."""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging import context
from evolutionary_neural_networks.sim_adapter.agents import SPATIAL_CHANNELS

# The center of the 3x3x3 body patch is the only reading guaranteed to be at the animal's current location.
CENTER = 13
NOISE = (1 / 32) ** 2


class History(NamedTuple):
    mean: Tensor
    variance: Tensor
    covariance: Tensor
    seen: Tensor


def width(brain):
    """One inherited coefficient per scalar and feedback plus a common forgetting rate."""
    return brain.config.scalar_inputs + 2


def start(energy, rule):
    n = energy.numel()
    outcomes = rule.shape[-1] - 1
    means = energy.new_zeros((n, SPATIAL_CHANNELS + outcomes))
    return History(
        means,
        torch.zeros_like(means),
        energy.new_zeros((n, SPATIAL_CHANNELS, outcomes)),
        energy.new_zeros((n, 1), dtype=torch.bool),
    )


def learn(history, local, outcomes, alive, rate):
    """Center observations before storing coactivity so a constant signal carries no association."""
    values = torch.cat((local, outcomes), -1)
    mean, variance, association, seen = history
    change = torch.where(seen, values - mean, 0.0)
    pre, post = change.split((local.shape[-1], outcomes.shape[-1]), -1)
    keep = 1 - rate
    next_mean = values - keep * change
    next_variance = keep * (variance + rate * change.square())
    links = keep[..., None] * (association + rate[..., None] * pre[:, :, None] * post[:, None])
    active = alive.reshape(-1, 1)
    return History(
        torch.where(active, next_mean, mean),
        torch.where(active, next_variance, variance),
        torch.where(active[..., None], links, association),
        seen | active,
    )


def project(history, rule):
    """Convert correlations to additive coefficients in the units of each original sensory channel."""
    n = history.covariance.shape[1]
    var = history.variance + NOISE
    weights = rule[..., :-1] * torch.rsqrt(var[:, n:])
    return (history.covariance * weights[:, None]).sum(2) / var[:, :n]


def combine(responses, delta):
    """Let each body shift the shared landing scores without mutating inherited parameters."""
    adjustment = torch.nn.functional.pad(delta[..., None], (0, context.STATE - 1, 0, context.FIELDS - delta.shape[1]))
    matrix = torch.nn.functional.pad(adjustment.flatten(1), (context.WIDTH, responses.shape[-1] - context.LOCAL_WIDTH))
    return responses + matrix


def sense(history, rule, obs, alive):
    stimuli = obs.spatial[..., CENTER, :].flatten(0, -2)
    signal = torch.cat((obs.scalar, obs.reward_delta[..., None] / 40), -1).flatten(0, -2)
    rate = (rule[..., -1:] - math.log(31)).sigmoid()
    return learn(history, stimuli, signal, alive, rate)
