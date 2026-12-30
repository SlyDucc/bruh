"""Share a body's estimates of local and held objects between interactions, calling and listening."""

from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging import sight, valuation
from evolutionary_neural_networks.scenarios.foraging.actions import KINDS
from evolutionary_neural_networks.scenarios.foraging.voice import VECTORS

VERBS = KINDS - 1
FEATURES = 8
TOOLS = VERBS * 12
SEND = 2 * FEATURES
LISTEN = 2 * VECTORS * (FEATURES + 1)
WIDTH = TOOLS + SEND + LISTEN
FIELDS = 12
STATE = 5
LOCAL_WIDTH = WIDTH + FIELDS * STATE
VISUAL_WIDTH = LOCAL_WIDTH + sight.WIDTH
VALUED = (LOCAL_WIDTH + valuation.WIDTH, VISUAL_WIDTH + valuation.WIDTH)
CAMERA = (VISUAL_WIDTH, VISUAL_WIDTH + valuation.WIDTH)
WIDTHS = (WIDTH, LOCAL_WIDTH, VISUAL_WIDTH, *VALUED)


class Geometry(NamedTuple):
    cells: Tensor
    targets: Tensor
    routes: Tensor
    motion: Tensor


class Changes(NamedTuple):
    movement: Tensor
    interaction: Tensor
    calls: Tensor
    gains: Tensor


def _expected(field, indices, poses):
    landed = field.gather(1, indices.flatten(1)).view_as(indices)
    return (landed * poses[:, :, None, :]).sum(-1)


def _interaction(weights, scalar, held, nearby, material_state, indices, poses, prices):
    """Let the effect learned through one action inform any other action on the same kind of object."""
    energy, loaded = scalar[:, 0], scalar[:, 8]
    state = torch.stack((torch.ones_like(energy), 2 * energy - 1, energy.pow(8)), -1)
    seen = torch.cat((state, loaded[:, None], held[:, None]), -1)
    carried = torch.cat((state * held[:, None], loaded[:, None]), -1)
    a, b, c = weights.reshape(-1, VERBS, 12).split((5, 4, 3), -1)
    direct = (a * seen[:, None]).sum(-1)
    stored = (b * carried[:, None]).sum(-1)
    if prices is not None:
        direct = direct + prices.targets
        stored = stored + prices.offsets
    holding = (c * state[:, None]).sum(-1) * loaded[:, None]
    expected = _expected(nearby, indices, poses)
    phase = _expected(material_state, indices, poses)
    scores = direct[:, None, :, None] * expected[:, :, None] + stored[:, None, :, None]
    scores = scores + holding[:, None, :, None] * phase[:, :, None]
    return torch.cat((torch.zeros_like(expected[..., :1]), scores.flatten(-2)), -1)


def displacement(weights, spatial, scalar, nearby, routes, poses):
    """Compare each predicted landing with the current cell using only the agent's local sensory patch."""
    near = spatial[..., 9:27, :].flatten(0, -3)
    fields = torch.cat((near, near[..., 5:6].abs(), nearby[:, :-1, None]), -1)
    energy, health, temp, air = scalar[:, 0], scalar[:, 1], scalar[:, 2], scalar[:, 15]
    state = torch.stack((torch.ones_like(energy), 2 * energy - 1, 1 - health, temp, 1 - air), -1)
    gains = (weights.reshape(-1, FIELDS, STATE) * state[:, None]).sum(-1)
    values = (fields * gains[:, None]).sum(-1)
    # Hidden and out-of-view cells have no reading to compare. Index four is the center of the body's 3x3 plane.
    visible = near[..., :5].abs().sum(-1) > 0
    difference = torch.where(visible, values - values[:, 4:5], 0.0)
    cells = torch.cat((difference, torch.zeros_like(difference[:, :1])), -1)
    ordinary = cells.gather(1, routes[..., 1])
    elevated = cells.gather(1, routes[..., 3])
    return ordinary * poses[..., 1] + elevated * poses[..., 2]


def prices(weights, scalar, activity, hearing):
    if weights is None or weights.shape[-1] not in VALUED:
        return None
    return valuation.project(weights[..., -valuation.WIDTH :], scalar, activity, hearing[1])


def scores(weights, obs, activity, prediction, geometry, heard, view, adjustment):
    """Use only sensors and earlier outcomes, without the material catalog or an agent identifier."""
    scalar = obs.scalar.flatten(0, -2)
    cells, indices, routes, motion = geometry
    tools, send, listen = weights[..., :WIDTH].split((TOOLS, SEND, LISTEN), -1)
    potential = prediction.potential
    nearby, held = potential[:, :-1], potential[:, -1] * scalar[:, 8]
    movement = torch.zeros_like(prediction.poses[..., 0])
    if weights.shape[-1] >= LOCAL_WIDTH:
        local = weights[..., WIDTH:LOCAL_WIDTH]
        movement = displacement(local, obs.spatial, scalar, nearby, routes, prediction.poses)
    interaction = _interaction(tools, scalar, held, nearby, cells[..., 3], indices, prediction.poses, adjustment)
    # Two time scales of observed gains distinguish a single change from repeated success.
    strongest = nearby.topk(2, -1).values
    private = torch.cat((strongest, scalar[:, 8:9], held[:, None], activity[:, :2], activity[:, 3:]), -1)
    calls = (send.reshape(-1, 2, FEATURES) * private[:, None]).sum(-1)
    listener = torch.cat((private, heard.abs().reshape(-1, 1)), -1)
    gains = (listen.reshape(-1, 2, VECTORS, FEATURES + 1) * listener[:, None, None]).sum(-1)
    if view is not None:
        visual = weights[..., LOCAL_WIDTH:VISUAL_WIDTH]
        extra = sight.project(visual, view, scalar, activity, motion, prediction.poses)
        return Changes(movement + extra[0], interaction, calls + extra[1], gains + extra[2])
    return Changes(movement, interaction, calls, gains)
