"""Verify optional place mutations preserve earlier readouts and follow both bodies into every continuation."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, continuations, evolve, places, search
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem


def _prepare(agent, folder, *blocks):
    argv = ["--start", str(folder), "--out", "unused"]
    args = evolve.parse_args(argv + (["--blocks", *blocks] if blocks else []))
    expanded = evolve.prepare(agent, args)
    return search.policy(expanded, search.parameters(expanded))


@pytest.mark.parametrize("blocks", [(), ("explore",), ("sight", "valuation"), ("explore", "sight", "valuation")])
def test_places_are_an_opt_in_tail_independent_of_other_mutations(tmp_path, blocks):
    source = _prepare(checkpoint.initialize(61), tmp_path, *blocks)
    assert source.place_weights is None
    old = search.Population.create(source)
    source = search.policy(source, old.sample(np.random.default_rng(8), 3)[1])
    agent = _prepare(source, tmp_path, "places")
    pool = search.Population.create(agent)
    width = len(old.center)
    np.testing.assert_array_equal(pool.center[:width], search.parameters(source))
    np.testing.assert_array_equal(pool.variance[:width], old.variance)
    np.testing.assert_array_equal(pool.variance[width:], np.square(places.SCALES))
    assert not pool.center[width:].any()
    for name in search.BLOCKS:
        mask = pool.active(name)
        np.testing.assert_array_equal(mask[:width], old.active(name))
        assert (mask[width:] == (name in ("places", "all"))).all()

    variants = pool.sample(np.random.default_rng(9), 3, "places")
    assert (variants[:, :width] == pool.center[:width]).all()
    np.testing.assert_array_equal(variants[1, width:], -variants[2, width:])
    winner = pool.update(variants, np.array([0.0, 1.0, -1.0]), "places")
    np.testing.assert_array_equal(winner.center[:width], pool.center[:width])
    np.testing.assert_array_equal(winner.variance[:width], old.variance)
    assert winner.center[width:].any()
    trained = search.policy(agent, winner.center)
    np.testing.assert_array_equal(search.parameters(trained), winner.center.astype(np.float32))
    for requested in ((), ("places",), ("sight", "valuation", "explore")):
        continued = _prepare(trained, tmp_path, *requested)
        torch.testing.assert_close(continued.place_weights, trained.place_weights, rtol=0, atol=0)


def test_places_follow_world_candidate_and_body_order_on_real_continuations(tmp_path, monkeypatch):
    agent = _prepare(checkpoint.initialize(13), tmp_path, "explore", "places")
    pool = search.Population.create(agent)
    variants = pool.sample(np.random.default_rng(42), 3, "places")
    race = search.Race(6, 0.97, 0.08, 2, 1)
    pairs = holdout_pairs(2)
    lives = next(continuations.starts(Ecosystem(12, 4, 0.0), agent, pairs))
    lives, _ = lives.run(agent, 5, race.epsilon)
    run = continuations.Lives.run

    def check_order(branches, selected, steps, epsilon):
        weights = selected.place_weights.reshape(len(pairs), len(variants), 2, places.WIDTH)
        expected = torch.as_tensor(variants[:, -places.WIDTH :], dtype=weights.dtype)
        torch.testing.assert_close(weights, expected[None, :, None].expand_as(weights))
        return run(branches, selected, steps, epsilon)

    monkeypatch.setattr(continuations.Lives, "run", check_order)
    results = race.returns(lives, agent, variants)
    for index, row in enumerate(variants):
        _, trace = run(lives, search.policy(agent, row), race.horizon, race.epsilon)
        changes = trace["reward"].sum(-1).numpy()
        np.testing.assert_allclose(results[:, index], changes @ (race.discount ** np.arange(race.horizon)))
