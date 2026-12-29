"""Verify group energy selection, repeated comparisons and ordinary world validation for a shared policy."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, continuations, evolve, search
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem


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


def test_one_generation_uses_both_densities_and_replays_the_selected_policy(tmp_path):
    source = tmp_path / "joint"
    checkpoint.save(source, checkpoint.initialize(41), 1)
    result = tmp_path / "result"
    sizes = "--generations 1 --population 4 --rounds 2 --duration 4 --stride 2 --horizon 3 --samples 1"
    budgets = "--worlds 2 --eval-worlds 2 --holdout-worlds 2 --eval-steps 6 --steps 8 --interval 2"
    evolve.main(["--start", str(source), "--out", str(result), *sizes.split(), *budgets.split()])
    report = json.loads((result / "summary.json").read_text())
    assert report["validation"]["generation"] in (0, 1)
    assert set(report["holdout"]) == {"standard", "rich"}
    for name in report["holdout"]:
        with np.load(result / name / "foraging-replay.npz") as z:
            assert z["signal_channels"] == 1
            assert z["food_interval"] == 2
            assert z["31000"].shape[1:] == (2, 13)


@pytest.mark.parametrize("flag,value", [("--rounds", "8"), ("--stride", "0"), ("--discount", "nan")])
def test_reject_unusable_search_before_running(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        evolve.options(["--start", str(tmp_path), "--out", "ignored", flag, value])
