"""Refine the inherited joint action with a continuous readout and private motor credit."""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS, N_ACTIONS
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS

CONTROLS = 7
FEATURES = CAMERA_INPUTS + SCALAR_INPUTS + N_ACTIONS + 9 + 1
WIDTH = CONTROLS * FEATURES


class History(NamedTuple):
    weights: Tensor
    eligibility: Tensor
    baseline: Tensor


def start(energy):
    weights = energy.new_zeros((*energy.shape, CONTROLS, FEATURES))
    return History(weights, torch.zeros_like(weights), torch.zeros_like(energy))


def _base(command):
    """Translate the old vertical and diagonal aim codes to quarter turns."""
    turn, forward, side, jump, pitch, yaw = command[..., :6].unbind(-1)
    pitch = torch.where(yaw.abs() < 0.25, pitch, pitch * 0.5)
    yaw = torch.where(yaw.abs() > 0.33, yaw, 0.0)
    return torch.stack((turn, forward, side, jump, pitch, yaw, torch.ones_like(turn)), -1)


def _feature_sum(terms):
    # A CUDA reduction can regroup terms when a row begins at a different alignment. Keep the same
    # feature count and give every sibling the same row alignment (test_duplicate_motor_rows).
    width = terms.shape[-1]
    if terms.is_cuda and width % 4:
        terms = torch.nn.functional.pad(terms, (0, -width % 4))[..., :width]
    return terms.sum(-1)


def _body_frame(pose, facing):
    """Turn world offsets and velocities to the current heading, the frame of the forward and side controls."""
    axis = facing @ torch.arange(4.0, device=pose.device)
    angle = (axis + pose[..., 6]) * (math.pi / 2)
    cos, sin = angle.cos()[..., None], angle.sin()[..., None]
    x, z = pose[..., (0, 3)], pose[..., (2, 5)]
    forward, side = cos * x + sin * z, cos * z - sin * x
    return torch.cat((torch.stack((forward, pose[..., (1, 4)], side), -1).flatten(-2), pose[..., 6:9]), -1)


def _bound(base, adjustment):
    values = (base + adjustment).clamp(-1, 1)
    turn, forward, side, _, pitch, yaw, effort = values.unbind(-1)
    scale = (forward.square() + side.square()).clamp_min(1).sqrt()
    # Sim climbs only at full height. A lower jump drops the body back into its cell.
    return torch.stack((turn, forward / scale, side / scale, base[..., 3], pitch, yaw, effort.clamp_min(0)), -1)


def correct(inherited, history, obs, pose, command, keys, epsilon, alive):
    """Track the actual perturbation after clipping, including coupling between forward and lateral speed."""
    bias = torch.ones_like(command[..., :1])
    motion = _body_frame(pose, obs.scalar[..., 4:8])
    features = torch.cat((obs.camera, obs.scalar[..., :SCALAR_INPUTS], command, motion, bias), -1)
    features = features / _feature_sum(features.square()).sqrt()[..., None]
    matrix = inherited.reshape(-1, CONTROLS, FEATURES).expand(alive.numel(), -1, -1).reshape_as(history.weights)
    correction = _feature_sum((matrix + history.weights) * features[..., None, :]).tanh()
    base = _base(command)
    center = _bound(base, correction)
    draws = randomness.uniform(randomness.fold_in(keys.reshape(-1, 2), 8711), (CONTROLS + 1,))
    draws = draws.reshape(*alive.shape, -1)
    noise = (draws[..., 1:] - 0.5) * 0.5 * (draws[..., :1] < epsilon)
    controls = _bound(base, correction + noise)
    # Effort can only affect a dig. Do not reinforce an unused motor.
    change = controls - center
    change = torch.cat((change[..., :6], change[..., 6:] * command[..., 11:12]), -1)
    trace = 0.9 * history.eligibility + change[..., None] * features[..., None, :]
    trace = torch.where(alive[..., None, None], trace, history.eligibility)
    issued = torch.cat((controls[..., :6], command[..., 6:], controls[..., 6:]), -1)
    return issued, History(history.weights, trace, history.baseline)


def learn(history, reward, alive):
    """Modulate recent motor perturbations by the signed reserve change above each body's moving average."""
    error = torch.where(alive, reward - history.baseline, 0.0)
    gain = 0.1 * (error / 40).tanh()
    weights = (history.weights + gain[..., None, None] * history.eligibility).clamp(-1, 1)
    return History(weights, history.eligibility, history.baseline + error / 32)
