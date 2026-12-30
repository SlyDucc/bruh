"""Verify private exploration odds, shared random draws, policy transfer and ordinary two-body continuations."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, continuations, evolve, exploration, search
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, select
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem


def _prepare(agent, *names):
    expanded = evolve.prepare(agent, SimpleNamespace(blocks=names, context=False))
    return search.policy(expanded, search.parameters(expanded))


def test_probability_preserves_the_endpoints_and_uses_each_bodys_sign_and_score_margin():
    weights = torch.zeros(2, exploration.INPUTS)
    weights[0, 8] = 1
    weights[1, -1] = 2
    heard = torch.tensor([[0.5, -0.5]])
    rates = exploration.project(weights, torch.zeros(1, 2, 16), torch.zeros(2, 3), heard)
    values = torch.tensor([[0.0, 1.0, -0.5], [1.0, 1.0, 0.0]])
    for index in (0, 1):
        for base in (0.0, 1.0):
            assert rates.probability(base, index, values).eq(base).all()
    torch.testing.assert_close(rates.probability(0.5, 0, values), heard.flatten().sigmoid())
    torch.testing.assert_close(rates.probability(0.5, 1, values), torch.tensor([1.0, 0.0]).sigmoid())


def test_interaction_confidence_uses_the_explored_motion_without_randomizing_speech():
    n = 128
    keys = randomness.split(randomness.key(1459), n)
    motion = torch.zeros(n, 2)
    signal = torch.tensor([[0.0, 1.0, -1.0]]).expand(n, -1)
    tools = torch.zeros(n, 2, 1 + len(AIMS) * (KINDS - 1))
    tools[:, 0, 1] = 5.0
    draws = randomness.uniform(randomness.fold_in(keys, 8707), (7,))
    rates = exploration.Rates(torch.tensor([[20.0, -20.0]]), torch.tensor([[0.0, 60.0]]))
    adaptive = select(motion, tools, signal, keys, 0.5, explore_signal=False, rates=rates)
    random = select(motion, tools, signal, keys, 1.0, explore_signal=False)
    torch.testing.assert_close(adaptive[:, 0], random[:, 0])
    assert adaptive[:, 2].eq(1).all()
    held = adaptive[:, 0] == 1
    assert held.any() and (~held).any() and (draws[:, 4] > 1e-7).all()
    assert adaptive[held, 1].eq(0).all() and random[held, 1].ne(0).any()
    torch.testing.assert_close(adaptive[~held, 1], random[~held, 1])


@pytest.mark.parametrize("blocks", [(), ("sight", "valuation")])
def test_zero_weights_preserve_trajectories_and_later_weights_round_trip(tmp_path, blocks):
    original = _prepare(checkpoint.initialize(61), *blocks)
    expanded = _prepare(original, "explore")
    assert not expanded.exploration.any()
    env = Ecosystem(20, 8, 0.05)
    pairs = holdout_pairs(3)
    _, before = next(env.episodes(original, pairs, 0.08, False))
    _, after = next(env.episodes(expanded, pairs, 0.08, False))
    for field in before:
        torch.testing.assert_close(before[field], after[field], rtol=0, atol=0)
    trial = replace(expanded, exploration=torch.linspace(-1.0, 1.0, exploration.WIDTH))
    checkpoint.save(tmp_path / "trial", trial, 3)
    restored = checkpoint.initialize(62, tmp_path / "trial")
    np.testing.assert_array_equal(search.parameters(restored), search.parameters(trial))
    continued = _prepare(restored, "senses", "sight", "valuation")
    torch.testing.assert_close(continued.exploration, trial.exploration)


def test_unequal_odds_stay_with_their_candidate_and_match_individual_returns():
    agent = _prepare(checkpoint.initialize(129), "explore", "valuation")
    pool = search.Population.create(agent)
    variants = pool.sample(np.random.default_rng(129), 3, "explore")
    variants[1:, -exploration.WIDTH] = [12.0, -12.0]
    variants[1:, -exploration.INPUTS] = [-12.0, 12.0]
    race = search.Race(18, 0.99, 0.08, 2, 1)
    env = Ecosystem(race.horizon, 5, 0)
    pairs = holdout_pairs(2)
    lives = next(continuations.starts(env, agent, pairs))
    results = race.returns(lives, agent, variants)
    assert not np.array_equal(results[:, 1], results[:, 2])
    for column, variant in enumerate(variants):
        _, trace = next(env.episodes(search.policy(agent, variant), pairs, race.epsilon, False))
        changes = trace["frames"][..., -1].sum(-1).numpy()
        np.testing.assert_allclose(results[:, column], changes @ (race.discount ** np.arange(race.horizon)))


def test_reject_invalid_exploration_weights(tmp_path):
    agent = _prepare(checkpoint.initialize(93), "explore")
    checkpoint.save(tmp_path / "trial", agent, 2)
    path = tmp_path / "trial/values.npz"
    with np.load(path) as data:
        payload = dict(data)
    for weights in (np.zeros(exploration.WIDTH - 1), np.full(exploration.WIDTH, np.nan)):
        np.savez(path, **{**payload, "exploration": weights})
        with pytest.raises(ValueError, match="exploration"):
            checkpoint.initialize(93, tmp_path / "trial")
    del payload["voice"]
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="exploration"):
        checkpoint.initialize(93, tmp_path / "trial")
