"""Check how private camera matches affect relative motion, communication and checkpoint transfer."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, context, evolve, search, sight
from evolutionary_neural_networks.scenarios.foraging.actions import Actions


def _visible():
    hits = torch.zeros(4, 3, 2, 4)
    hits[0, 2, 0] = torch.tensor((1, 3, 0, 4))
    hits[1, 0, 0] = torch.tensor((1, 3, 0, -4))
    hits[2, 2, 0] = hits[0, 2, 0]
    effects = torch.tensor(((12, 0), (12, 0), (-12, 0), (12, 0)))
    return sight.View(hits, effects)


def _scores(weights, view):
    motion = Actions.create("cpu").motion
    scalar = torch.ones(4, 16)
    poses = torch.zeros(4, len(motion), 3)
    poses[:, :, 1] = 1
    return sight.project(weights, view, scalar, torch.zeros(4, 5), motion, poses)


def test_displacements_mirror_with_relative_position_and_can_reverse_with_experience():
    weights = torch.zeros(sight.WIDTH)
    weights[0] = 1
    motion = Actions.create("cpu").motion
    values, calls, gains = _scores(weights, _visible())
    side_step = (motion[:, 0] == 0) & (motion[:, 2] == 1) & (motion[:, 3] == 0)
    score = values[:, side_step].flatten()
    target = 0.8 * np.tanh(1.2)
    torch.testing.assert_close(score, torch.tensor([target, -target, -target, 0], dtype=score.dtype))
    assert torch.equal(_scores(-weights, _visible())[0], -values)
    assert calls.eq(0).all() and gains.eq(0).all()


def test_distant_cues_can_change_both_call_and_response_but_cannot_reach_another_body():
    weights = torch.zeros(4, sight.WIDTH)
    weights[0, sight.MOTION] = 1
    weights[1, sight.MOTION + sight.SEND] = -1
    weights[3] = 2
    movement, calls, gains = _scores(weights, _visible())
    assert movement.eq(0).all()
    assert calls[0, 0].item() == pytest.approx(np.tanh(1.2))
    assert gains[1, 0, 0].item() == pytest.approx(-np.tanh(1.2))
    assert calls.count_nonzero() == gains.count_nonzero() == 1


def test_enabling_queries_extends_prior_readouts_and_further_training_keeps_them(tmp_path):
    old = torch.linspace(-1, 1, context.LOCAL_WIDTH)
    agent = replace(checkpoint.initialize(36), responses=old, lifetime_rate=0.8)
    transfer = search.policy(agent, search.parameters(agent))
    args = SimpleNamespace(context=False, blocks=["sight"])
    ready = evolve.prepare(transfer, args)
    torch.testing.assert_close(ready.responses[: context.LOCAL_WIDTH], old)
    assert ready.responses[context.LOCAL_WIDTH :].eq(0).all()
    ready.responses[-1] = 3
    checkpoint.save(tmp_path / "camera", ready, 7)
    loaded = checkpoint.initialize(39, tmp_path / "camera")
    continued = evolve.prepare(loaded, SimpleNamespace(context=True, blocks=["senses"]))
    np.testing.assert_array_equal(search.parameters(ready), search.parameters(continued))
