"""Verify group energy selection, repeated comparisons and ordinary world validation for a shared policy."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, continuations, evolve, search, train
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem


@pytest.mark.parametrize("discount", [0.0, 0.5, 0.999])
def test_live_reserve_changes_only_the_score_for_unused_energy_after_death(discount):
    bodies = SimpleNamespace(alive=torch.tensor([[True, True]]), energy=torch.tensor([[80.0, 20.0]]))
    changes = torch.tensor([[[[1.0, -1.0], [-3.0, -2.0], [0.0, 2.0]]]])
    rewards = changes.expand(1, 2, 3, 2)
    reserve = bodies.energy[:, None, None] + rewards.cumsum(2)
    reserve[:, 1, 1:, 0] = 0.0
    scores = {"reward": rewards, "reserve": reserve}
    race = search.Race(3, discount, 0.08, 2, 1)
    original = race.score(scores, bodies)
    live = replace(race, selection="live-reserve").score(scores, bodies)
    np.testing.assert_allclose(live[:, 0], original[:, 0])
    np.testing.assert_allclose(live[:, 1], original[:, 1] - 78 * discount)
    torch.testing.assert_close(rewards, changes.expand_as(rewards))


def test_losing_or_tied_finalists_cannot_move_the_center():
    distribution = search.Population.create(checkpoint.initialize(71))
    members = distribution.sample(np.random.default_rng(88), 4)
    updated = distribution.update(members, np.array([0.0, -3.0, 0.0, -2.0]))
    np.testing.assert_array_equal(updated.center, distribution.center)
    assert (updated.variance > 0).all()
    winner = distribution.update(members, np.array([0.0, 0.1, -1.0, -2.0]))
    np.testing.assert_allclose(winner.center, 0.3 * members[1] + 0.7 * members[0])


def test_race_scores_real_energy_changes_relative_to_the_parent():
    base = replace(checkpoint.initialize(7), lifetime_rate=0.8)
    population = search.Population.create(base)
    rng = np.random.default_rng(59)
    candidates = population.sample(rng, 6)
    first = search.policy(base, candidates[0])
    env = Ecosystem(9, 4, 0.0)
    pairs = holdout_pairs(3)
    lives = next(continuations.starts(env, first, pairs))
    race = search.Race(9, 0.97, 0.08, 2, 2)
    observed = race.returns(lives, first, candidates[:2])
    for i in range(2):
        _, data = next(env.episodes(search.policy(base, candidates[i]), pairs, race.epsilon, False))
        frame = data["frames"]
        delta = torch.where(frame[..., 6] > 0, frame[..., 12] - frame[..., 4], 0.0)
        np.testing.assert_allclose(observed[:, i], delta.sum(-1).numpy() @ (race.discount ** np.arange(9)))
    stages = race.compete(rng, [search.Pool.create(lives)], first, candidates)
    assert [scores.shape for _, scores in stages] == [(2, 6), (4, 3)]
    for ids, scores in stages:
        assert ids[0] == 0
        assert not scores[:, 0].any()


def test_rounds_pool_uneven_batches_before_balancing_and_use_distinct_starts():
    base = replace(checkpoint.initialize(151), lifetime_rate=0.8)
    agent = search.policy(base, search.parameters(base))
    env = Ecosystem(11, 3, 0.05)
    pairs = holdout_pairs(5)
    parts = [
        continuations.experience(next(continuations.starts(env, agent, batch)), agent, 5, 3, 0.08)
        for batch in (pairs[:4], pairs[4:])
    ]
    pool = search.Pool.create(continuations.combine(parts))
    assert len(pool.probabilities) == 10
    assert pool.lives.state.step.tolist() == [0] * 4 + [3] * 4 + [0, 3]
    draws = pool.draws(np.random.default_rng(50), [1, 2, 4])
    assert torch.cat(draws).unique().numel() == 7
    assert [len(r) for r in draws] == [1, 2, 4]
    last = pool.lives.take(torch.tensor([8, 9]))
    torch.testing.assert_close(last.plan, parts[1].plan)
    assert last.state.brain_carry["experience"].visits.sum() == 6


@pytest.mark.parametrize("options", ["", "--listen-at-receipt --blocks listen valuation"])
def test_one_generation_uses_both_densities_and_replays_the_selected_policy(tmp_path, options):
    source = tmp_path / "joint"
    checkpoint.save(source, checkpoint.initialize(41), 1)
    result = tmp_path / "result"
    sizes = "--generations 1 --population 4 --rounds 2 --duration 4 --stride 2 --horizon 3 --samples 1"
    budgets = "--worlds 2 --eval-worlds 2 --holdout-worlds 2 --eval-steps 6 --steps 8 --interval 2"
    evolve.main(["--start", str(source), "--out", str(result), *sizes.split(), *budgets.split(), *options.split()])
    if options:
        # A transferred silent policy can use the ordinary states until speech emerges.
        history = json.loads((result / "history.jsonl").read_text())
        assert history["receipts"] == [0, 0]
    report = json.loads((result / "summary.json").read_text())
    assert report["validation"]["generation"] in (0, 1)
    assert set(report["holdout"]) == {"standard", "rich"}
    for name in report["holdout"]:
        measurements = report["holdout"][name]
        assert measurements["plant_changes"] == measurements["plant_losses"] + measurements["plant_pushes"]
        assert measurements["plant_losses"] == measurements["plant_digs"] + measurements["plants"]
        assert 0 <= measurements["died_with_energy"] + measurements["finished"] <= 1
        with np.load(result / name / "foraging-replay.npz") as z:
            assert z["signal_channels"] == 1
            assert z["food_interval"] == 2
            assert z["31000"].shape[1:] == (2, 13)
    args = train.options(["--start", str(result / "g0001"), "--out", "unused"])
    with pytest.raises(ValueError, match="foraging.evolve"):
        train.training_agent(args)


@pytest.mark.parametrize("flag,value", [("--rounds", "8"), ("--stride", "0"), ("--discount", "nan")])
def test_reject_unusable_search_before_running(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        evolve.options(["--start", str(tmp_path), "--out", "ignored", flag, value])
