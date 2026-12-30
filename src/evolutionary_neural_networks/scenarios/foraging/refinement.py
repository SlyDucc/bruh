"""Adjust joint action scores using the predicted end of each move and the agent's own recent experience."""

import torch

from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS

INPUTS = 7
MOTION = 7
OUTPUTS = MOTION + KINDS - 1
WIDTH = INPUTS * OUTPUTS


def _movement(motion, poses, grounded, previous):
    turn, forward, side, jump = motion.unbind(-1)
    intent = forward.abs() + side.abs()
    # Pose 1 is a translation for a grounded walk and a vertical step for a jump or fall.
    ordinary, elevated = poses[..., 1], poses[..., 2]
    horizontal = grounded * intent * ((1 - jump) * ordinary + jump * elevated)
    vertical = (1 - grounded + grounded * jump) * (ordinary + elevated)
    straight = 1 - turn.abs()
    axes = torch.stack((forward * straight - side * turn, side * straight + forward * turn))
    alignment = previous[:, 1:3] @ axes
    fixed = torch.stack((turn.abs(), forward, intent, jump), -1).expand(len(poses), -1, -1)
    return torch.cat((fixed, torch.stack((horizontal, vertical, alignment), -1)), -1)


def scores(weights, scalar, previous, motion, poses, activity):
    """Apply one shared matrix or a batch of inherited matrices. The private estimates stay with the body."""
    scalar = scalar.flatten(0, -2)
    reserve, health = scalar[:, 0], scalar[:, 1]
    body = torch.stack((torch.ones_like(reserve), 2 * reserve - 1, reserve.pow(8), 1 - health), -1)
    context = torch.cat((body, activity), -1)
    values = (weights.reshape(-1, OUTPUTS, INPUTS) * context[:, None]).sum(-1)
    motor, verbs = values.split((MOTION, KINDS - 1), -1)
    basis = _movement(motion, poses, scalar[:, 3:4], previous.flatten(0, -2))
    movement = (basis * motor[:, None]).sum(-1)
    tools = torch.cat((torch.zeros_like(verbs[:, :1]), verbs.repeat_interleave(len(AIMS), -1)), -1)
    return movement, tools[:, None]
