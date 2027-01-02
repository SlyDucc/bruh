"""Modulate interaction scores and aim preferences with a private body and spatial observation."""

import math

import torch

from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS, SPATIAL_CELLS, SPATIAL_CHANNELS

FEATURES = SCALAR_INPUTS + SPATIAL_CELLS * SPATIAL_CHANNELS
DIRECTIONS = (KINDS - 1) * len(AIMS)
OUTPUTS = KINDS + DIRECTIONS
WIDTH = 2 * (FEATURES + 2 * OUTPUTS)


def _response(weights, scalar, spatial):
    # The endpoints use the same observation. Interpolating by fill lets an inherited change spare the other endpoint.
    body = scalar[..., :SCALAR_INPUTS].reshape(-1, SCALAR_INPUTS)
    inputs = torch.cat((body, spatial.reshape(len(body), -1)), -1)
    projection, bias, response = weights.reshape(-1, 2, WIDTH // 2).split((FEATURES, OUTPUTS, OUTPUTS), -1)
    # Normalize by the observation's length so the size of a change does not grow with the number of visible cells.
    norm = inputs.square().sum(-1).clamp_min(1).rsqrt()
    context = (projection * inputs[:, None]).sum(-1) * norm[:, None]
    endpoints = bias + context[..., None] * response
    effect = torch.lerp(endpoints[:, 0], endpoints[:, 1], body[:, 8:9])
    verbs, aims = effect.split((KINDS, DIRECTIONS), -1)
    offsets = torch.cat((verbs[:, :1], verbs[:, 1:].repeat_interleave(len(AIMS), -1)), -1)
    return offsets, aims


def project(weights, obs):
    if weights is None:
        return None
    read = cuda_kernel(_response) if weights.is_cuda else _response
    return read(weights, obs.scalar, obs.spatial)


def redraw_aim(weights, direction, verb, sample):
    """Replace one verb's fixed directional preference, keeping its sensory and inventory responses."""
    # Reranking cannot change the verb or motion (test_direction_changes_do_not_bid_for_the_verb_or_its_motion).
    start = FEATURES + KINDS + verb * len(AIMS)
    endpoints = weights.reshape(2, -1)[:, start : start + len(AIMS)]
    inherited = direction + endpoints.mean(0)
    endpoints.add_(sample - inherited)


def perturb(shift, rng, scale):
    """Vary an offset or its sensory response in one inventory state without selecting a favored interaction."""
    if scale == 0:
        return
    row = shift.reshape(2, -1)[rng.integers(2)]
    bias, response = row[FEATURES:].reshape(2, -1)
    output = bias
    if rng.integers(2):
        # Change both factors together so the first mutation can express a sensory response from a zero founder.
        row[:FEATURES] = rng.standard_normal(FEATURES)
        output = response
    if rng.integers(2):
        change = output[:KINDS]
    else:
        # A small change can swap two similar directions. Spread the scale over the whole aim vector.
        change = output[KINDS:]
        scale /= math.sqrt(DIRECTIONS)
    change[:] = rng.standard_normal(len(change)) * (scale * 2 ** rng.uniform(-2, 2))
