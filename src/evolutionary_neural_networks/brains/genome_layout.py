"""Validate a growing brain's inherited depth and wiring before replay or expansion."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.temporal import value_inputs
from evolutionary_neural_networks.brains.io import CAMERA_FILTERS, BrainConfig


def _array(genome, name, shape, dtype=torch.float32):
    value = genome.get(name)
    if not isinstance(value, (torch.Tensor, np.ndarray)) or value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    tensor = torch.as_tensor(value)
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    return tensor


def _check_range(value, name, low, high):
    # vmap rejects tensor conditions in Python branches. Check ranges when loading the archive.
    # See test_projected_io.py::test_mixed_depth_population_replays_and_widens_past_projection_width.
    if not torch._C._functorch.is_batchedtensor(value) and ((value < low) | (value > high)).any():
        raise ValueError(f"{name} must be between {low} and {high}")


def _check_packed(syn, brain, batch):
    if not isinstance(syn, dict):
        raise ValueError("syn must contain the packed readout")
    on = syn.get("on")
    if not isinstance(on, (torch.Tensor, np.ndarray)) or not on.ndim:
        raise ValueError("missing packed synapse flags")
    slots = brain.slots if brain.levels else on.shape[-1]
    if not slots:
        raise ValueError("expected a positive number of synapse slots")
    shape = (*batch, slots)
    _array(syn, "on", shape, torch.bool)
    _check_range(_array(syn, "src", shape, torch.int32), "src", 0, brain.n_nodes - 1)
    _check_range(_array(syn, "dst", shape, torch.int32), "dst", 0, brain.m - 1)
    if brain.levels:
        _array(syn, "level0", shape, torch.int8)
    else:
        _array(syn, "w0", shape)
        _check_range(_array(syn, "ends", (*batch, brain.m), torch.int32), "ends", 0, slots)


def _check_value(genome, config):
    if not config.td_value:
        if {"td_w0", "td_log_eta"} & genome.keys():
            raise ValueError("unexpected value genes without GROW_TD_VALUE")
        return
    batch = genome["node_mask"].shape[:-1]
    _array(genome, "td_w0", (*batch, value_inputs(config)))
    _array(genome, "td_log_eta", batch)


def check_layers(genome: dict, config: BrainConfig, *, legacy: bool = False) -> None:
    """Check one genome or a population, restoring depth for archives that predate per-brain counts."""
    _check_value(genome, config)
    depth, width = config.residual_layers, config.projection_width
    if config.camera != ("camera_filters" in genome):
        raise ValueError("camera_filters must match GROW_CAMERA")
    if not width and {"input_w", "input_bias"} & genome.keys():
        raise ValueError("unexpected input_w or input_bias for a brain without a projection")
    if not depth and not width:
        if {"layer_w", "layer_gate", "layer_count"} & genome.keys():
            raise ValueError("unexpected layer parameters for a brain with no residual layers")
        return

    brain = GrowingBrain(config)
    mask = genome.get("node_mask")
    if not isinstance(mask, (torch.Tensor, np.ndarray)) or mask.ndim not in (1, 2):
        raise ValueError("expected a node_mask for one genome or a population")
    batch = tuple(mask.shape[:-1])
    _array(genome, "node_mask", (*batch, brain.m))
    if width:
        _array(genome, "input_w", (*batch, width, brain.projection_inputs))
        _array(genome, "input_bias", (*batch, width))
        if config.camera:
            _array(genome, "camera_filters", (*batch, CAMERA_FILTERS, 5))
    if "syn" in genome:
        _check_packed(genome["syn"], brain, batch)
    if "syn" not in genome or brain.levels or "w0" in genome or "conn_mask" in genome:
        for name in ("w0", "conn_mask"):
            _array(genome, name, (*batch, brain.m, brain.n_nodes))

    squares = (*batch, depth)
    side = width or brain.m
    gate = _array(genome, "layer_gate", squares)
    _array(genome, "layer_w", (*squares, side, side))
    if legacy and "layer_count" not in genome:
        genome["layer_count"] = gate.new_full(batch, depth, dtype=torch.int64)
    count = _array(genome, "layer_count", batch, torch.int64)
    _check_range(count, "layer_count", 0, depth)
