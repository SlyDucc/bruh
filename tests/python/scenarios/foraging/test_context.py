"""Check transfer of learned estimates and credit assignment across whole, private two-body histories."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    context,
    continuations,
    exploration,
    memory,
    places,
    search,
)
from evolutionary_neural_networks.scenarios.foraging.actions import NEAR, Actions
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.policy import TILE


def _agent():
    base = replace(checkpoint.initialize(173), lifetime_rate=0.8, responses=torch.zeros(context.VALUED[-1]))
    return search.policy(base, search.parameters(base))


def test_landing_senses_use_observed_cells_and_the_probability_of_reaching_them():
    actions = Actions.create("cpu")
    routes = actions.routes[1:].expand(2, -1, -1)
    positions = torch.zeros(2, len(actions.motion), 3)
    positions[:, :, 1] = 0.4
    positions[:, :, 2] = 0.15
    readings = torch.zeros(1, 2, 54, 10)
    readings[0, 0, 9:27, 0] = 1
    readings[0, :, 13, 5] = 0.25
    readings[0, :, 22, 5] = 0.75
    readings[0, :, 25, 5] = -0.75
    weights = torch.zeros(context.FIELDS, context.STATE)
    weights[5, 0] = 1
    values = context.displacement(weights, readings, torch.zeros(2, 16), torch.zeros(2, NEAR + 1), routes, positions)
    forward = (actions.motion[:, 1] == 1) & (actions.motion[:, 0] == 0)
    assert values[0, forward & (actions.motion[:, 3] == 0)].item() == pytest.approx(0.2)
    assert values[0, forward & (actions.motion[:, 3] == 1)].item() == pytest.approx(-0.25)
    assert values[1].eq(0).all()


def test_available_gain_and_object_estimates_remain_separate_and_private():
    energy = torch.full((1, 2), 150.0)
    table = memory.start(energy, context=True)
    cells = torch.zeros(2, NEAR + 1, TILE)
    cells[:, 13, :5] = torch.tensor([1, 0.25, 0.3, 0.2, 0.35])
    table.cues[0, 0] = cells[0, 13, :5]
    table.last[0, 0] = 1.0
    table.outcomes[0, 0, 1] = torch.tensor([1.0, 20.0, 0.0])
    actions = Actions.create("cpu")
    targets = actions.targets[1:].expand(2, -1, -1, -1)
    routes = actions.routes[1:].expand(2, -1, -1)
    pred = memory.predict(table, cells, targets, routes, energy, 150, inventory=cells[:, 13, :5])
    assert pred.effect.eq(0).all()
    assert pred.potential is not None
    assert pred.potential[0, -1] == pred.potential[0, 13] > 0
    assert pred.potential[1].eq(0).all()


@pytest.mark.parametrize("block", search.BLOCKS)
def test_each_block_changes_only_the_selected_parameters_and_their_spread(block):
    agent = replace(_agent(), exploration=torch.zeros(exploration.WIDTH))
    if block == "places":
        agent = replace(agent, place_weights=torch.zeros(places.WIDTH))
    initial = search.Population.create(agent)
    members = initial.sample(np.random.default_rng(73), 4, block)
    selected = initial.update(members, np.array([0.0, 2.0, 1.0, -1.0]), block)
    active = initial.active(block)
    assert active.any() and (selected.center[active] != initial.center[active]).all()
    np.testing.assert_array_equal(initial.center[~active], selected.center[~active])
    np.testing.assert_array_equal(initial.variance[~active], selected.variance[~active])


def test_zero_extension_reproduces_the_original_trajectory_and_round_trips(tmp_path):
    pair = _agent()
    prior = replace(pair, responses=None)
    game = Ecosystem(18, 5, 0.05)
    pairs = holdout_pairs(2)
    _, first = next(game.episodes(prior, pairs, 0.5, False))
    _, second = next(game.episodes(pair, pairs, 0.5, False))
    for name in first:
        torch.testing.assert_close(first[name], second[name], atol=0, rtol=0)
    checkpoint.save(tmp_path / "fit", pair, 8)
    restored = checkpoint.initialize(174, tmp_path / "fit")
    np.testing.assert_array_equal(search.parameters(pair), search.parameters(restored))
    old = replace(pair, responses=pair.responses[: context.WIDTH])
    checkpoint.save(tmp_path / "small", old, 4)
    reloaded = checkpoint.initialize(175, tmp_path / "small")
    np.testing.assert_array_equal(search.parameters(old), search.parameters(reloaded))


def test_contextual_batched_returns_agree_with_individual_episodes():
    agent = _agent()
    race = search.Race(10, 0.98, 0.07, 2, 1)
    policies = search.Population.create(agent).sample(np.random.default_rng(23), 4)
    game = Ecosystem(race.horizon, 4, 0.05)
    pairs = holdout_pairs(2)
    starts = next(continuations.starts(game, agent, pairs))
    returns = race.returns(starts, agent, policies)
    for i, weights in enumerate(policies):
        _, trial = next(game.episodes(search.policy(agent, weights), pairs, race.epsilon, False))
        reward = trial["frames"][..., -1].sum(-1).numpy()
        np.testing.assert_allclose(returns[:, i], reward @ (race.discount ** np.arange(race.horizon)))
