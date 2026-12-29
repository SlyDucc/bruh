"""Learn the camera, projection and hidden weights from local exploration traces and delayed feedback."""

from __future__ import annotations

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.config import active_layers
from evolutionary_neural_networks.brains.io import CAMERA_FILTERS, camera_noise
from evolutionary_neural_networks.brains.plasticity import W_MAX, sigmoid


def _camera_sample(key):
    return randomness.normal(randomness.split(key, 5)[4], (CAMERA_FILTERS, 5))


def layer_carry(brain, key):
    """Keep each individual's lifetime adjustments separate from the inherited weights."""
    width = brain.n_nodes
    shapes = {
        "projection": (width, brain.projection_inputs + 1),
        "hidden": (brain.config.residual_layers, width, width),
    }
    memory = {}
    if brain.config.camera:
        shapes["camera"] = (CAMERA_FILTERS, 5)
        memory["camera_probe"] = _camera_sample(key)
    for name, shape in shapes.items():
        memory[name + "_shift"] = key.new_zeros(shape, dtype=torch.float32)
        memory[name + "_trace"] = key.new_zeros(shape, dtype=torch.float32)
    return memory


def _shift(carry, name, amount):
    previous = carry[name + "_shift"]
    return (previous + amount * carry[name + "_trace"]).clamp(-W_MAX, W_MAX)


def _tag(inputs, noise):
    # Normalize the change in drive on a repeat of the same input, independent of the number of columns.
    return noise[:, None] * (inputs / inputs.square().sum().clamp_min(1.0))[None, :]


def _project(genome, inputs, groups, shift, noise):
    weights = genome["input_w"] + shift[:, :-1]
    bias = genome["input_bias"] + shift[:, -1]
    if groups is not None:
        groups = groups[(weights * inputs).abs().argmax(dim=1)]
    pre = torch.tanh(weights @ inputs + bias + noise)
    return pre, groups, _tag(torch.cat([inputs, inputs.new_ones(1)]), noise)


def _hidden(genome, pre, groups, shift, noise, trace):
    gates = torch.where(active_layers(genome), genome["layer_gate"], 0.0)
    tags = []
    for index in range(gates.shape[0]):
        gate = gates[index]
        weights = genome["layer_w"][index] + shift[index]
        sample = noise[index]
        mixed = gate * torch.tanh(weights @ pre + sample)
        kept = (1.0 - gate) * pre
        if groups is not None:
            source = (weights * pre).abs().argmax(dim=1)
            groups = torch.where(mixed.abs() > kept.abs(), groups[source], groups)
        tags.append(torch.where(gate != 0, _tag(pre, sample), 0.0))
        pre = torch.where(gate != 0, kept + mixed, pre)
    if tags:
        trace = trace + torch.stack(tags)
    return pre, groups, trace


def plastic_features(genome, carry, inputs, groups, signal, sees_camera):
    """Reward the prior probes before perturbing the current decision. No backward pass is needed."""
    amount = torch.exp(genome["log_eta"]).clamp_max(1.0) * signal
    retain = sigmoid(genome["logit_trace"])
    projection = _shift(carry, "projection", amount)
    hidden = _shift(carry, "hidden", amount)
    # The readout uses draws zero through two for the next step, motor noise and quantization.
    key = randomness.split(carry["rng"], 4)[3]
    noise = randomness.normal(key, (1 + hidden.shape[0], projection.shape[0]))
    noise = noise * torch.exp(genome["log_noise"]).clamp_max(1.0)
    pre, groups, tag = _project(genome, inputs, groups, projection, noise[0])
    pre, groups, trace = _hidden(genome, pre, groups, hidden, noise[1:], retain * carry["hidden_trace"])
    updates = {
        "projection_shift": projection,
        "projection_trace": retain * carry["projection_trace"] + tag,
        "hidden_shift": hidden,
        "hidden_trace": trace,
    }
    if "camera_probe" in carry:
        # Sensing happened before reward processing, so the updated filters apply to the next camera frame.
        updates["camera_shift"] = _shift(carry, "camera", amount)
        sample = camera_noise(genome, carry) if sees_camera else 0.0
        updates["camera_trace"] = retain * carry["camera_trace"] + sample
        updates["camera_probe"] = _camera_sample(randomness.split(carry["rng"])[0])
    return pre, groups, updates
