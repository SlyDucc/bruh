"""Verify continuous hand coordinates, bounds, independent transmission and private motor credit."""

import math
from types import SimpleNamespace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import hand, steering
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, MOVES, Actions, _aim
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS
from evolutionary_neural_networks.sim_adapter.fields import BODY_HEIGHT, POSE_WIDTH


def _inputs(choices):
    command = Actions.create("cpu").commands(torch.tensor(choices)).unsqueeze(0)
    shape = command.shape[:-1]
    pose = torch.zeros(*shape, POSE_WIDTH)
    obs = SimpleNamespace(camera=torch.zeros(*shape, CAMERA_INPUTS), scalar=torch.zeros(*shape, SCALAR_INPUTS))
    obs.scalar[..., 4] = 1
    return command, obs, pose


def _align(command, obs, pose, actual, weights):
    return hand.align(weights, obs.scalar, pose, steering._base(command), command, actual, actual)[1]


def test_centered_body_recovers_the_local_table_for_every_turn_and_aim_without_a_visible_target():
    choices = [(move, 1 + aim, 0) for move in range(len(MOVES)) for aim in range(len(AIMS))]
    command, obs, pose = _inputs(choices)
    actual = steering._base(command)
    actual[..., 4:6] = -0.37
    result = _align(command, obs, pose, actual, torch.ones(hand.WIDTH))
    turn, pitch, yaw = result[0, :, [0, 4, 5]].unbind(-1)
    angle = (turn + yaw) * (math.pi / 2)
    reach = pitch * (math.pi / 2)
    ray = torch.stack((angle.cos() * reach.cos(), reach.sin() + (BODY_HEIGHT - 1) / 2, angle.sin() * reach.cos()), -1)
    expected = [_aim(MOVES[m][0], *AIMS[a - 1]) for m, a, _ in choices]
    assert torch.equal(ray.round().long(), torch.tensor(expected))


def test_nearest_face_uses_the_current_subcell_pose_in_each_cardinal_frame():
    diagonal = 1 + AIMS.index((1, 0.29))
    command, obs, pose = _inputs([(0, diagonal, 0)] * 4)
    obs.scalar[0, :, 4:8] = torch.eye(4)
    pose[0, :, 0] = torch.tensor([-0.2, 0, 0.2, 0])
    pose[0, :, 2] = torch.tensor([0, -0.2, 0, 0.2])
    pose[..., 6] = 0.2
    actual = steering._base(command)
    result = _align(command, obs, pose, actual, torch.ones(hand.WIDTH))
    expected = torch.tensor([math.atan2(0.55, 0.7) * 2 / math.pi, -0.2])
    torch.testing.assert_close(result[..., 4:6], expected.expand(1, 4, 2))


def test_heading_wraps_before_yaw_clipping_and_uses_the_actual_turn():
    command, obs, pose = _inputs([(5, 2, 0), (10, 3, 0), (5, 2, 0), (10, 3, 0)])
    pose[..., 6] = torch.tensor([0.49, -0.5, -0.4, 0.4])
    actual = steering._base(command)
    actual[..., 0] *= 0.9
    result = _align(command, obs, pose, actual, torch.ones(hand.WIDTH))
    torch.testing.assert_close(result[0, :, 5], torch.tensor([0.61, -0.6, 1.0, -1.0]))


def test_boundary_and_vertical_rays_are_finite_and_vertical_requests_do_not_sweep():
    command, obs, pose = _inputs([(0, 1 + AIMS.index((p, 0)), 0) for p in (-1, 1, 0)])
    pose[..., :3] = -0.5
    pose[..., 1] = 0
    obs.scalar[..., 4:8] = torch.tensor([0, 0, 1, 0])
    actual = steering._base(command)
    actual[..., 4:6] = 0.37
    result = _align(command, obs, pose, actual, torch.full((hand.WIDTH,), 2.0))
    assert torch.isfinite(result).all() and result.abs().max() <= 1
    torch.testing.assert_close(result[0, :2, 4], torch.tensor([-1.0, 1.0]))
    assert torch.equal(result[0, :2, 5], actual[0, :2, 5])


def test_active_verbs_mix_independently_across_bodies_and_preserve_idle_movement_and_effort():
    choices = [(0, 0, 0)] + [(0, 1 + i * len(AIMS), 1) for i in range(hand.WIDTH)]
    command, obs, pose = _inputs(choices * 2)
    actual = steering._base(command)
    actual[..., 4:6] = -0.8
    weights = torch.arange(1, KINDS).float() / KINDS
    rows = torch.cat((weights.expand(KINDS, -1), -weights.expand(KINDS, -1)))
    result = _align(command, obs, pose, actual, rows)
    expected = -0.8 * (1 - weights)
    torch.testing.assert_close(result[0, 1:KINDS, 4:6], expected[:, None].expand(-1, 2))
    assert torch.equal(result[0, 0], actual[0, 0])
    assert torch.equal(result[0, KINDS:], actual[0, KINDS:])
    assert torch.equal(result[..., :4], actual[..., :4]) and torch.equal(result[..., 6], actual[..., 6])


@pytest.mark.parametrize("epsilon", (0.0, 1.0))
def test_neutral_transfer_and_eligibility_after_alignment(epsilon):
    command, obs, pose = _inputs([(0, 1 + i, 1) for i in range(len(AIMS))])
    alive = torch.ones(command.shape[:-1], dtype=torch.bool)
    history = steering.start(alive.float())
    keys = randomness.key(11).expand(*alive.shape, 2)

    def issue(rate, alignment):
        return steering.correct(
            torch.zeros(steering.WIDTH), history, obs, pose, command, keys, rate, alive, alignment=alignment
        )

    old, state = issue(epsilon, None)
    same, neutral = issue(epsilon, torch.zeros(hand.WIDTH))
    assert torch.equal(old, same) and torch.equal(state.eligibility, neutral.eligibility)
    aligned, update = issue(epsilon, torch.ones(hand.WIDTH))
    center, _ = issue(0.0, torch.ones(hand.WIDTH))
    assert torch.equal(old[..., :4], aligned[..., :4]) and torch.equal(old[..., 6:], aligned[..., 6:])
    torch.testing.assert_close(update.eligibility[..., 4:6, :].norm(dim=-1), (aligned - center)[..., 4:6].abs())
