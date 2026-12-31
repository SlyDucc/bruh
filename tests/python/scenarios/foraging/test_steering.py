"""Check transfer, bounded movement and signed private credit for the continuous motor readout."""

from types import SimpleNamespace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import steering
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, Actions
from evolutionary_neural_networks.scenarios.world.brain_io import motor_actions
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS, BodyConfig
from evolutionary_neural_networks.sim_adapter.fields import POSE_WIDTH


def _commands():
    indices = torch.arange(len(AIMS))
    chosen = torch.stack((indices, 1 + indices, indices % 3), -1)
    return Actions.create("cpu").commands(chosen).unsqueeze(0)


def _correct(command, weights, epsilon):
    shape = command.shape[:-1]
    obs = SimpleNamespace(camera=torch.zeros(*shape, CAMERA_INPUTS), scalar=torch.zeros(*shape, SCALAR_INPUTS))
    keys = randomness.key(14).expand(*shape, 2)
    live = torch.ones(shape, dtype=torch.bool)
    return steering.correct(
        weights,
        steering.start(torch.zeros(shape)),
        obs,
        torch.zeros(*shape, POSE_WIDTH),
        command,
        keys,
        epsilon,
        live,
    )


def test_zero_readout_translates_aim_without_changing_verb_signal_or_locomotion():
    old = _commands()
    updated, history = _correct(old, torch.zeros(steering.WIDTH), 0.0)
    assert torch.equal(old[..., :4], updated[..., :4])
    assert torch.equal(old[..., 6:], updated[..., 6:13])
    assert not history.eligibility.any()
    assert updated[0, 3, 4:6].tolist() == [-1, 0]
    assert updated[0, 6, 4:6].tolist() == [-0.5, 0]
    actions = motor_actions(updated, torch.ones(old.shape[:-1], dtype=torch.bool), BodyConfig(), continuous=True)
    assert actions.motion.shape[-1] == 7 and actions.signal.shape[-1] == 1
    assert (actions.interaction == 1).all()
    assert (actions.motion[..., 6] == 1).all()


def test_continuous_credit_is_private_and_changes_sign_with_energy():
    cmd = _commands()[:, :1].expand(1, 3, -1)
    command, history = _correct(cmd, torch.zeros(steering.WIDTH), 1.0)
    assert command[..., :6].abs().max() <= 1
    assert command[..., 1:3].square().sum(-1).max() <= 1
    assert history.eligibility.any()
    learned = steering.learn(history, torch.tensor([[30.0, -30.0, 30.0]]), torch.tensor([[True, True, False]]))
    assert learned.weights[0, 0].any()
    assert torch.equal(learned.weights[0, 0], -learned.weights[0, 1])
    assert not learned.weights[0, 2].any() and not history.weights.any()


def test_inherited_residuals_can_combine_forward_and_lateral_motion():
    cmd = _commands()[:, :2]
    weights = torch.zeros(2, steering.CONTROLS, steering.FEATURES)
    weights[1, 2, -1] = 4
    command, _ = _correct(cmd, weights.flatten(1), 0.0)
    assert command[0, 0, 2] == 0
    assert (command[0, 1, 1:3] > 0).all()
    torch.testing.assert_close(command[0, 1, 1:3].norm(), torch.tensor(1.0))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_duplicate_motor_rows(device):
    """An unchanged policy and its copy must choose the same continuous motion in every sibling position."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = torch.Generator(device="cpu").manual_seed(824)
    count = 7
    shape = (count, 2)

    def duplicate(width):
        return torch.randn(1, 2, width, generator=rng, device="cpu").repeat(count, 1, 1).to(device)

    obs = SimpleNamespace(camera=duplicate(CAMERA_INPUTS), scalar=duplicate(SCALAR_INPUTS))
    weights = 0.25 * duplicate(steering.WIDTH).flatten(0, 1)
    pose = duplicate(POSE_WIDTH)
    command = _commands()[:, :2].repeat(count, 1, 1).to(device)
    keys = randomness.key(14, device=device).expand(*shape, 2)
    live = torch.ones(shape, dtype=torch.bool, device=device)
    motor = steering.start(torch.zeros(shape, device=device))

    for reward in (13.0, -2.0):
        issued, motor = steering.correct(weights, motor, obs, pose, command, keys, 1.0, live)
        motor = steering.learn(motor, torch.full(shape, reward, device=device), live)
        for values in (issued, motor.eligibility, motor.weights, motor.baseline):
            assert torch.equal(values, values[:1].expand_as(values))
    assert motor.eligibility.any()
