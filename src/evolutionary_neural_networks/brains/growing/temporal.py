"""Predict future reward from sensed inputs with a local, per-life TD(lambda) value neuron (ADR 0011)."""

from __future__ import annotations

import math

import torch

from evolutionary_neural_networks.brains.io import CAMERA_INPUTS, BrainConfig
from evolutionary_neural_networks.brains.plasticity import M_SCALE, W_MAX, modulator_signal

DISCOUNT = 0.99
TRACE_DECAY = DISCOUNT * 0.96


def value_inputs(config: BrainConfig) -> int:
    """Count bias, spatial channels, body readings and camera in that order."""
    camera = CAMERA_INPUTS if config.camera else 0
    return 1 + config.spatial_cells * config.spatial_channels + camera + config.scalar_inputs


def value_genes(config: BrainConfig, nodes) -> dict:
    """Start without a predicted gain, including when upgrading a population."""
    batch = nodes.shape[:-1]
    return {
        "td_w0": nodes.new_zeros((*batch, value_inputs(config))),
        "td_log_eta": nodes.new_full(batch, math.log(0.05)),
    }


def with_value_head(genomes, old, new):
    """Keep camera columns aligned when scalar channels are added on transfer."""
    if not old.td_value and not new.td_value:
        return genomes
    if not new.td_value:
        return {name: value for name, value in genomes.items() if name not in ("td_w0", "td_log_eta")}
    if not old.td_value:
        return {**genomes, **value_genes(new, genomes["node_mask"])}
    if value_inputs(old) == value_inputs(new):
        return genomes
    count = CAMERA_INPUTS if old.camera else 0
    end = value_inputs(old) - count
    previous = genomes["td_w0"]
    weights = previous.new_zeros((*previous.shape[:-1], value_inputs(new)))
    weights[..., :end] = previous[..., :end]
    if count:
        weights[..., -count:] = previous[..., -count:]
    return {**genomes, "td_w0": weights}


def value_carry(config, key):
    inputs = value_inputs(config)
    return {
        "td_w": key.new_zeros(inputs, dtype=torch.float32),
        "td_previous": key.new_zeros(inputs, dtype=torch.float32),
        "td_trace": key.new_zeros(inputs, dtype=torch.float32),
        "td_cost": key.new_zeros((), dtype=torch.float32),
    }


def td_off(params: dict) -> dict:
    """Use the original immediate modulator and leave the value neuron fixed."""
    if "td_log_eta" not in params:
        return params
    return {**params, "td_log_eta": torch.full_like(params["td_log_eta"], -torch.inf)}


def _features(config, obs):
    # A fixed sensory basis avoids changing the prediction when the actor learns from the very same reward.
    parts = [obs.spatial.flatten(), obs.scalar]
    if config.camera:
        parts.append(obs.camera if obs.camera is not None else obs.scalar.new_zeros(CAMERA_INPUTS))
    values = torch.cat(parts)
    unit = values * torch.rsqrt(values.square().sum().clamp_min(1.0))
    return torch.cat([unit.new_ones(1), unit])


def learning_feedback(config, genome, carry, obs):
    """Use the previous decision's trace for the transition that ended at the current observation."""
    immediate, started = modulator_signal(carry, obs)
    if not config.td_value:
        return immediate, started, {}
    features = _features(config, obs)
    weights = torch.where(started, carry["td_w"], genome["td_w0"])
    previous = torch.tanh(weights @ carry["td_previous"])
    current = torch.tanh(weights @ features)
    reward = (obs.reward_delta - carry["td_cost"]) / M_SCALE
    surprise = torch.tanh(reward + DISCOUNT * current - previous)
    rate = torch.exp(genome["td_log_eta"]).clamp_max(1.0)
    active = started & ~obs.born & (rate > 0.0)
    signal = torch.where(active, surprise, immediate)

    # Bound a single update even after a long sequence of almost identical observations.
    trace = carry["td_trace"]
    step = rate * surprise * torch.rsqrt(trace.square().sum().clamp_min(1.0))
    learned = torch.clamp(weights + step * trace, -W_MAX, W_MAX)
    memory = {
        "td_w": torch.where(active, learned, weights),
        "td_previous": features,
        "td_trace": features + TRACE_DECAY * torch.where(active, trace, 0.0),
        "td_cost": torch.zeros_like(carry["td_cost"]),
    }
    return signal, started, memory
