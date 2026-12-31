"""Sense local air motion in body coordinates and project it into the growing brain and action scores."""

import math

import torch

from evolutionary_neural_networks.scenarios.foraging import credit
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS

CHANNELS = ("forward", "right", "speed")
SPEED = HEAT_FIELDS.index("wind_speed")
REFERENCE_SPEED = 9.0


def width(projection):
    return len(CHANNELS) * (projection + credit.MOTORS + credit.TOOLS)


def observe(body, heat):
    """Read airflow at the end of the physical step. The next decision has no access to future weather."""
    # Sim encodes wind as +x, -x, +z, -z and body headings as +x, +z, -x, -z.
    travel = (heat.direction >> 1) + 2 * (heat.direction & 1)
    relative = (travel[..., None] - body.facing) & 3
    speed = heat.readings[..., SPEED]
    signed = torch.where(relative < 2, speed, -speed)
    along = torch.where((relative & 1) == 0, signed, 0.0)
    right = torch.where((relative & 1) == 1, signed, 0.0)
    if body.pose is not None:
        # Heading is the fraction of a quarter turn left after updating facing. Aim moves independently.
        angle = body.pose[..., 6] * (math.pi / 2)
        c, s = angle.cos(), angle.sin()
        along, right = c * along + s * right, c * right - s * along
    return torch.stack((along, right, speed), -1)


def project(weights, sample, params, scores):
    """Keep the inherited camera and scalar layout intact when adding the three new sensory columns."""
    channels = len(CHANNELS)
    matrix = weights.reshape(-1, weights.shape[-1] // channels, channels)
    change = (matrix * (sample.reshape(-1, 1, channels) / REFERENCE_SPEED)).sum(-1)
    size = change.shape[-1] - credit.MOTORS - credit.TOOLS
    hidden, motion, tools = change.split((size, credit.MOTORS, credit.TOOLS), -1)
    if size:
        bias = params["input_bias"]
        params = {**params, "input_bias": bias + hidden.reshape_as(bias)}
    if scores is not None:
        motion, tools = motion + scores[0], tools + scores[1]
    return params, (motion, tools)
