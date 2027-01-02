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

from ...brains.io import CAMERA_INPUTS, GRID_INPUTS, BrainAction, BrainConfig, BrainObs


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


def observations(senses, reward_delta: Tensor, camera: Tensor | None = None) -> BrainObs:
    """Pair the shared sensor readings with each agent's own feedback."""
    spatial, scalar, aim = senses
    obs = BrainObs(spatial, scalar, aim, reward_delta, torch.zeros_like(reward_delta, dtype=torch.bool))
    return obs if camera is None else obs.with_camera(camera)


def _check(name, array, shape, dtype=torch.float32):
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f"expected {name} {shape} {dtype}, got {tuple(array.shape)} {array.dtype}")


def motor_actions(logits: Tensor, alive: Tensor, body: BodyConfig, *, continuous=False) -> Actions:
    """Check motor outputs before splitting them into native command fields."""
    if continuous and logits.shape[-1] == n_actions_for(body) + 1:
        _check("logits", logits, (*alive.shape, n_actions_for(body) + 1))
        command = decode_actions(logits[..., :-1])
        return command._replace(motion=torch.cat((command.motion, logits[..., -1:]), -1))
    _check("logits", logits, (*alive.shape, n_actions_for(body)))
    return decode_actions(logits)


def _check_obs(obs, scalars):
    if type(obs) is not BrainObs:
        raise TypeError("expected BrainObs")
    _check("spatial", obs.spatial, (SPATIAL_CELLS, SPATIAL_CHANNELS))
    _check("scalar", obs.scalar, (scalars,))
    _check("aim_features", obs.aim_features, (SPATIAL_CHANNELS,))
    _check("reward_delta", obs.reward_delta, ())
    _check("born", obs.born, (), torch.bool)
    if obs.camera is not None:
        _check("camera", obs.camera, (CAMERA_INPUTS,))
    if obs.camera_grid is not None:
        _check("camera grid", obs.camera_grid, (GRID_INPUTS,))


def _check_action(action, outputs):
    if type(action) is not BrainAction:
        raise TypeError("expected BrainAction")
    _check("logits", action.logits, (outputs,))


def brain_step(brain, body: BodyConfig):
    """Return one agent's apply function with input and output checks."""
    config = getattr(brain, "config", None)
    if isinstance(config, BrainConfig):
        check_brain_config(config, body)
    scalars = scalar_inputs_for(body)
    outputs = n_actions_for(body)

    def apply(params, carry, obs: BrainObs):
        _check_obs(obs, scalars)
        action, next_carry = brain.apply(params, carry, obs)
        _check_action(action, outputs)
        return action, next_carry

    return apply


def _check_batch(x, alive):
    if x.shape[: alive.ndim] != alive.shape:
        raise ValueError(f"expected world and agent dimensions {tuple(alive.shape)}, got {tuple(x.shape)}")


def genomes_without_layer_fields(genomes, alive):
    fixed = genomes.copy()
    for name in ("layer_w", "layer_gate", "layer_count"):
        if name in fixed:
            _check_batch(fixed.pop(name), alive)
    return fixed


def _flat_inputs(alive, *inputs):
    def flatten(x):
        _check_batch(x, alive)
        return x.flatten(0, alive.ndim - 1)

    return tree_map(flatten, inputs)


def brain_actions(brain, body, genomes, carry, obs, alive, can_act=None):
    """Map a single brain over all world and agent axes, freezing the memory of dead agents."""

    inputs = _flat_inputs(alive, genomes, carry, obs)
    actions, updated = torch.vmap(brain_step(brain, body))(*inputs)
    return _mask_actions(actions, updated, carry, alive, can_act)


def project_inputs(brain, body, genomes, carry, obs, alive):
    """Project each agent's senses and previous state before mixing the hidden layers."""
    check_brain_config(brain.config, body)
    scalars = scalar_inputs_for(body)

    def project(params, memory, senses):
        _check_obs(senses, scalars)
        return brain.sense(params, memory, senses)

    return torch.vmap(project)(*_flat_inputs(alive, genomes, carry, obs))


def readout_actions(brain, body, genomes, carry, signals, alive, can_act):
    """Apply each agent's plastic readout to its mixed features."""
    outputs = n_actions_for(body)

    def readout(params, memory, features):
        action, updated = brain.readout(params, memory, features)
        _check_action(action, outputs)
        return action, updated

    actions, updated = torch.vmap(readout)(*_flat_inputs(alive, genomes, carry), signals)
    return _mask_actions(actions, updated, carry, alive, can_act)


def _mask_actions(actions, updated, carry, alive, can_act):
    acting = alive if can_act is None else alive & can_act
    logits = torch.where(acting[..., None], actions.logits.reshape(*alive.shape, -1), 0.0)

    def freeze(new, old):
        mask = alive.reshape(alive.shape + (1,) * (old.ndim - alive.ndim))
        return torch.where(mask, new.reshape(old.shape), old)

    return logits, tree_map(freeze, updated, carry)
