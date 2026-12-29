"""Check the effect of learned displacement estimates, checkpoint transfer and batched policy changes."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, refinement, voice
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.continuations import starts


def _agent(weights):
    return replace(
        checkpoint.initialize(81), lifetime_rate=0.8, voice=voice.Voice(torch.zeros(voice.WIDTH)), feedback=weights
    )


def test_an_agent_can_value_climbing_independently_of_jumping_in_place():
    weights = torch.zeros(refinement.OUTPUTS, refinement.INPUTS)
    weights[4, 0] = 1
    actions = _agent(None).policy.actions
    poses = torch.zeros(2, len(actions.motion), 3)
    poses[0, :, 1] = 1
    poses[1, :, 2] = 1
    scalar = torch.ones(1, 2, 16)
    previous = torch.zeros(1, 2, 13)
    movements, _ = refinement.scores(weights, scalar, previous, actions.motion, poses, torch.zeros(2, 3))
    jump = (actions.motion[:, 3] == 1) & (actions.motion[:, 1] == 1)
    assert not movements[0, jump].any()
    assert (movements[1, jump] == 1).all()


def test_feedback_round_trips_and_branches_keep_independent_decisions(tmp_path):
    weights = torch.randn(refinement.WIDTH, generator=torch.Generator().manual_seed(1256))
    agent = _agent(weights)
    checkpoint.save(tmp_path / "trial", agent, 1)
    loaded = checkpoint.initialize(1, tmp_path / "trial")
    torch.testing.assert_close(weights, loaded.feedback)
    env = Ecosystem(12, 6, 0.05)
    world = next(starts(env, agent, holdout_pairs(4)))
    _, original = world.run(loaded, 12, 0.15)
    _, inherited = world.run(_agent(None), 12, 0.15)
    feedback = torch.stack((weights, torch.zeros_like(weights)))
    data = world.compare(loaded, loaded.voice.weights.expand(2, -1), 12, 0.15, feedback=feedback)
    for field in original:
        torch.testing.assert_close(original[field], data[field][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(inherited[field], data[field][:, 1], rtol=0, atol=0)
    assert not torch.equal(inherited["reward"], original["reward"])
    path = tmp_path / "trial/values.npz"
    with np.load(path) as z:
        payload = dict(z)
    np.savez(path, **{**payload, "feedback": np.array([np.nan])})
    with pytest.raises(ValueError, match="feedback"):
        checkpoint.initialize(1, tmp_path / "trial")
