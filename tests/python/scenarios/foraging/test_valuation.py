"""Check reserve-dependent action scores, communication history and optional projection transfer."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    context,
    evolve,
    memory,
    search,
    valuation,
    voice,
)
from evolutionary_neural_networks.scenarios.foraging.actions import NEAR, Actions
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.policy import TILE


def _body():
    body = replace(checkpoint.initialize(101), lifetime_rate=0.8)
    body = evolve.prepare(body, SimpleNamespace(blocks=["senses"], context=True))
    values = search.Population.create(body).sample(np.random.default_rng(103), 2)[1]
    return search.policy(body, values)


def _prepare(agent, *blocks):
    return evolve.prepare(agent, SimpleNamespace(context=False, blocks=blocks))


def test_unused_gain_changes_action_ranking_separately_from_private_estimates():
    energy = torch.tensor([[145.0, 75.0]])
    table = memory.start(energy, context=True)
    cells = torch.zeros(2, NEAR + 1, TILE)
    cells[:, 13, :5] = torch.tensor([0.5, 1, 0.2, 0.3, 0.7])
    table.cues[:, 0] = cells[:, 13, :5]
    table.last[:, 0] = 1
    table.outcomes[:, 0, 2] = torch.tensor([1.0, 45, 0])
    table.outcomes[:, 0, 4] = torch.tensor([1.0, -3, 0])
    original = table.outcomes.clone()
    vector = torch.zeros(valuation.WIDTH)
    vector[valuation.PRIVATE] = -0.5
    prices = valuation.project(vector, torch.zeros(2, 16), table.activity, voice.start(energy, remember=True))
    inventory = torch.zeros(2, 5)
    before, potential = memory._read(table, cells, energy, 150, inventory)
    after, new = memory._read(table, cells, energy, 150, inventory, prices)
    torch.testing.assert_close(before[:, 13, 2], torch.tensor([5.0, 45]))
    torch.testing.assert_close(after[:, 13, 2], torch.tensor([-15.0, 45]))
    torch.testing.assert_close(before[:, :, 4], after[:, :, 4])
    torch.testing.assert_close(new, potential)
    torch.testing.assert_close(original, table.outcomes)


def test_heard_amplitudes_follow_the_listener_and_decay_after_the_call():
    energy = torch.ones(1, 2)
    history = voice.start(energy, remember=True)
    live = torch.ones_like(energy, dtype=torch.bool)
    obs = SimpleNamespace(scalar=torch.zeros(1, 2, 19), reward_delta=torch.zeros_like(energy))
    obs.scalar[0, 0, -3:] = torch.tensor([-0.5, 0, 1])
    prior = torch.zeros(1, 2, 13)
    sensor = voice.Voice(torch.zeros(voice.WIDTH))
    initial, _ = sensor.observe(obs, history, prior, live)
    blocked, _ = replace(sensor, mode="deaf").observe(obs, history, prior, live)
    assert blocked.eq(0).all()
    obs.scalar.zero_()
    prior[:, :, 0] = 1
    newer, _ = sensor.observe(obs, initial, prior, live)
    torch.testing.assert_close(initial[0, 0, 5:7], torch.tensor([-0.0625, 0.0625]))
    torch.testing.assert_close(newer[..., 5:7], initial[..., 5:7] * 0.875)
    assert not newer[..., -3:].any() and not newer[:, 1].any()
    vector = torch.zeros(valuation.WIDTH)
    vector[valuation.PERSONAL + 2 * valuation.SOUNDS + 2] = 1
    prices = valuation.project(vector, obs.scalar[..., :-3], torch.zeros(2, 5), newer)
    assert prices.offsets[0, 0] < 0 and prices.offsets.count_nonzero() == 1
    assert not prices.targets.any()


@pytest.mark.parametrize("first", ["sight", "valuation"])
def test_adding_groups_in_either_order_keeps_the_same_saved_parameters(tmp_path, first):
    body = _prepare(_body(), first)
    vector = search.Population.create(body).sample(np.random.default_rng(97), 2)[1]
    trained = search.policy(body, vector)
    checkpoint.save(tmp_path / "stage", trained, 7)
    loaded = checkpoint.initialize(3, tmp_path / "stage")
    expanded = _prepare(loaded, "sight", "valuation")
    assert len(expanded.responses) == context.VALUED[-1]
    torch.testing.assert_close(loaded.responses[: context.LOCAL_WIDTH], expanded.responses[: context.LOCAL_WIDTH])
    if first == "sight":
        torch.testing.assert_close(loaded.responses, expanded.responses[: context.VISUAL_WIDTH])
        assert not expanded.responses[context.VISUAL_WIDTH :].any()
    else:
        torch.testing.assert_close(loaded.responses[context.LOCAL_WIDTH :], expanded.responses[context.VISUAL_WIDTH :])
        assert not expanded.responses[context.LOCAL_WIDTH : context.VISUAL_WIDTH].any()
    np.testing.assert_array_equal(search.parameters(_prepare(expanded, "senses")), search.parameters(expanded))


def test_new_weights_at_zero_preserve_behavior_from_a_trained_parent():
    before = _body()
    after = _prepare(before, "valuation")
    env = Ecosystem(16, 6, 0.05)
    runs = [next(env.episodes(agent, holdout_pairs(3), 0.1, False))[1] for agent in (before, after)]
    for key in runs[0]:
        torch.testing.assert_close(runs[0][key], runs[1][key], rtol=0, atol=0)


def test_every_verb_can_use_the_two_auditory_signs_independently():
    n = 2
    motion = Actions.create("cpu").motion
    targets = torch.full((n, len(motion), 2, 3), NEAR, dtype=torch.long)
    targets[:, :, 0, 0] = 0
    poses = torch.zeros(n, len(motion), 3)
    poses[..., 0] = 1
    local = torch.zeros(n, NEAR + 1)
    local[:, 0] = 1
    hearing = torch.zeros(n, 10)
    hearing[:, -3] = torch.tensor([-0.25, 0.25])
    weights = torch.zeros(valuation.WIDTH)
    weights[-valuation.VERBS * valuation.SOUNDS :: valuation.SOUNDS] = 1
    scalar = torch.zeros(n, 16)
    prices = valuation.project(weights, scalar, torch.zeros(n, 5), hearing)
    values = context._interaction(
        torch.zeros(context.TOOLS), scalar, torch.zeros(n), local, local, targets, poses, prices
    )
    torch.testing.assert_close(values[:, 0, 1::2], hearing[:, -3:-2].expand(-1, valuation.VERBS))
    assert values[:, :, ::2].eq(0).all()
