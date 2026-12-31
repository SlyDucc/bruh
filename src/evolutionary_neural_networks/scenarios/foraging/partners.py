"""Pair compatible evolved action scores while keeping each body's own observation and learning state."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import mobility

OPTIONAL = (
    "feedback",
    "responses",
    "exploration",
    "place_weights",
    "credit_rule",
    "steering",
    "wind_weights",
    "heat_weights",
    "mobility_weights",
    "handling_weights",
    "conditional_weights",
    "hand_alignment",
)


def check_checkpoint(path: Path):
    """Fail before loading if a newer policy would lose a readout in this comparison."""
    with np.load(path / "values.npz", allow_pickle=False) as saved:
        base = {"weights", "active", "lifetime_rate", "voice", "inventory_mask", "reach_memory"}
        unknown = set(saved.files) - base - set(OPTIONAL)
    if unknown:
        raise ValueError(f"Unsupported --partner checkpoint arrays in {path}: {', '.join(sorted(unknown))}")


def _same(left, right):
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_same(value, right[name]) for name, value in left.items())
        )
    return (
        isinstance(right, torch.Tensor)
        and left.dtype == right.dtype
        and left.device == right.device
        and torch.equal(left, right)
    )


def _stack(name, left, right):
    if left is None and right is None:
        return None
    if name == "mobility_weights":
        left, right = mobility.match(left, right)
    if left is None or right is None or left.ndim != 1 or left.shape != right.shape:
        raise ValueError(f"Partner checkpoints need matching {name} shapes")
    return torch.stack((left, right))


def pair(left, right):
    """Keep the common brain and fitted values, with one row per body for the evolved weights."""
    if left.voice is None or right.voice is None:
        raise ValueError("--partner requires voice weights in both checkpoints")
    if left.inventory_mask != right.inventory_mask:
        raise ValueError("Partner policies need the same inventory mask")
    if left.reach_memory != right.reach_memory:
        raise ValueError("Partner policies need the same reach memory setting")
    if left.voice.mode != right.voice.mode:
        raise ValueError("Partner policies need the same hearing mode")
    if left.brain.config != right.brain.config or not _same(left.genome, right.genome):
        raise ValueError("Partner checkpoints need the same brain configuration and inherited genome")
    if not _same(left.weights, right.weights):
        raise ValueError("Partner checkpoints need the same fitted action weights")
    if left.lifetime_rate != right.lifetime_rate:
        raise ValueError("Partner checkpoints need the same lifetime learning rate")
    calls = _stack("voice", left.voice.weights, right.voice.weights)
    extra = {name: _stack(name, getattr(left, name), getattr(right, name)) for name in OPTIONAL}
    return replace(left, voice=replace(left.voice, weights=calls), **extra)


def expand(agent, world_count):
    """Repeat the pair in world order, preserving the hearing mode and any donor recording."""
    voice = agent.voice
    if voice is None or voice.weights.ndim == 1 or len(voice.weights) == 2 * world_count:
        return agent
    if len(voice.weights) != 2:
        raise ValueError("Expected one row of voice weights per partner")
    extra = {name: getattr(agent, name) for name in OPTIONAL}
    rows = {name: value.repeat(world_count, 1) for name, value in extra.items() if value is not None}
    return replace(agent, voice=replace(voice, weights=voice.weights.repeat(world_count, 1)), **rows)
