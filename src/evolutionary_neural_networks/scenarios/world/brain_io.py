"""Bind each brain to the observations and motor outputs of its world (ADRs 0012 and 0033)."""

import torch
from torch import Tensor

from evolutionary_neural_networks.sim_adapter.agents import (
    SPATIAL_CELLS,
    SPATIAL_CHANNELS,
    BodyConfig,
    n_actions_for,
    scalar_inputs_for,
)
from evolutionary_neural_networks.sim_adapter.environment import Actions
from evolutionary_neural_networks.tensors import tree_map

from ...brains.io import BrainAction, BrainConfig, BrainObs


def decode_actions(logits: Tensor) -> Actions:
    """Select one interaction from the six scores, with the first choice winning a tie."""
    bounded = torch.where(torch.isfinite(logits), logits.clamp(-1, 1), 0)
    interaction = bounded[..., 7:13].argmax(dim=-1).to(torch.uint8)
    signal = torch.cat((bounded[..., 6:7], bounded[..., 13:]), dim=-1)
    return Actions(bounded[..., :6], interaction, signal)


def check_brain_config(config: BrainConfig, body: BodyConfig) -> None:
    """Reject incompatible genomes before their weights reach a matrix multiply."""
    if (config.spatial_cells, config.spatial_channels) != (SPATIAL_CELLS, SPATIAL_CHANNELS):
        raise ValueError(f"expected spatial inputs ({SPATIAL_CELLS}, {SPATIAL_CHANNELS})")
    if (config.scalar_inputs, config.n_outputs) != (scalar_inputs_for(body), n_actions_for(body)):
        raise ValueError(
            f"no body has {config.scalar_inputs} scalar inputs and {config.n_outputs} outputs "
            f"with {body.signal_channels} signal channels"
        )


def observations(senses, reward_delta: Tensor) -> BrainObs:
    """Pair the shared sensor readings with each agent's own feedback."""
    spatial, scalar, aim = senses
    return BrainObs(spatial, scalar, aim, reward_delta, torch.zeros_like(reward_delta, dtype=torch.bool))


def _check(name, array, shape, dtype=torch.float32):
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f"expected {name} {shape} {dtype}, got {tuple(array.shape)} {array.dtype}")


def motor_actions(logits: Tensor, alive: Tensor, body: BodyConfig) -> Actions:
    """Check motor outputs before splitting them into native command fields."""
    _check("logits", logits, (*alive.shape, n_actions_for(body)))
    return decode_actions(logits)


def brain_step(brain, body: BodyConfig):
    """Return one agent's apply function with input and output checks."""
    config = getattr(brain, "config", None)
    if isinstance(config, BrainConfig):
        check_brain_config(config, body)
    scalars = scalar_inputs_for(body)
    outputs = n_actions_for(body)

    def apply(params, carry, obs: BrainObs):
        if type(obs) is not BrainObs:
            raise TypeError("expected BrainObs")
        _check("spatial", obs.spatial, (SPATIAL_CELLS, SPATIAL_CHANNELS))
        _check("scalar", obs.scalar, (scalars,))
        _check("aim_features", obs.aim_features, (SPATIAL_CHANNELS,))
        _check("reward_delta", obs.reward_delta, ())
        _check("born", obs.born, (), torch.bool)
        action, next_carry = brain.apply(params, carry, obs)
        if type(action) is not BrainAction:
            raise TypeError("expected BrainAction")
        _check("logits", action.logits, (outputs,))
        return action, next_carry

    return apply


def brain_actions(brain, body, genomes, carry, obs, alive, can_act=None):
    """Map a single brain over all world and agent axes, freezing the memory of dead agents."""

    def flatten(x):
        if x.shape[: alive.ndim] != alive.shape:
            raise ValueError(f"expected world and agent dimensions {tuple(alive.shape)}, got {tuple(x.shape)}")
        return x.flatten(0, alive.ndim - 1)

    inputs = tree_map(flatten, (genomes, carry, obs))
    actions, updated = torch.vmap(brain_step(brain, body))(*inputs)
    acting = alive if can_act is None else alive & can_act
    logits = torch.where(acting[..., None], actions.logits.reshape(*alive.shape, -1), 0.0)

    def freeze(new, old):
        mask = alive.reshape(alive.shape + (1,) * (old.ndim - alive.ndim))
        return torch.where(mask, new.reshape(old.shape), old)

    return logits, tree_map(freeze, updated, carry)
