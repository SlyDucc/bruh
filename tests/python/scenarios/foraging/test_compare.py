"""Check paired foraging estimates and the live-only holdout replay on small ordinary ecosystems."""

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, paired, voice
from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, Ecosystem


def test_resample_whole_worlds_and_pool_exposure_within_each_draw():
    env = Ecosystem(10, 2, 0.0)
    seeds = [31000, 31001]
    draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    scores = dict(
        seeds=seeds,
        alive=np.array([[10, 10], [2, 2]]),
        meals=np.array([[5, 7], [2, 0]]),
        fed=np.array([[True, True], [True, False]]),
        net=np.array([[15, -5], [-30, -40]]),
        reserve=np.array([[8, 4], [0, 0]]) * CONFIG.body.max_energy,
        plants=np.array([[0, 1], [0, 1]]),
        plant_losses=np.array([[1, 1], [0, 1]]),
        plant_pushes=np.array([[2, 2], [0, 0]]),
        heard=np.array([[0, 5], [1, 2]]),
    )
    live = paired.estimates(scores, env, seeds, draws)
    assert live["alive"].tolist() == [6, 10, 6, 6, 2]
    assert live["net"][0] == -15
    assert live["both_fed"].tolist() == [0.5, 1, 0.5, 0.5, 0]
    assert live["mutual"].tolist() == [0.5, 0, 0.5, 0.5, 1]
    assert live["reserve"].tolist() == [0.375, 0.75, 0.375, 0.375, 0]
    for name, count in (("plants", 2), ("plant_losses", 3), ("plant_pushes", 4)):
        assert live[name + "_rate"][0] == pytest.approx(count * 1000 / 24)
    np.testing.assert_allclose(live["plants_rate"][[1, -1]], [50, 250])
    control = dict(scores, meals=np.array([[4, 6], [0, 0]]), heard=np.zeros((2, 2)))
    delta = paired.difference(live, paired.estimates(control, env, seeds, draws))
    assert delta["meals"] == {"delta": 1.0, "ci95": [1.0, 1.0]}
    assert delta["mutual"]["ci95"] == pytest.approx([0.0375, 0.9625])


@pytest.mark.parametrize("seeds", [[31001, 31000], [31000, 31000]])
def test_reject_misaligned_and_duplicate_worlds(seeds):
    expected = sorted(seeds)
    with pytest.raises(ValueError, match="unique holdout seeds"):
        paired.estimates({"seeds": seeds}, Ecosystem(4, 2, 0.0), expected, np.array([[0, 1]]))


def test_compare_uses_holdout_pairs_and_records_only_live(tmp_path):
    base = replace(checkpoint.initialize(251), lifetime_rate=0.8)
    weights = torch.randn(voice.WIDTH, generator=torch.Generator().manual_seed(810))
    checkpoint.save(tmp_path / "start", replace(base, voice=voice.Voice(weights)), 1)
    checkpoint.save(tmp_path / "baseline", base, 1)
    out = tmp_path / "out"
    args = ["--start", str(tmp_path / "start"), "--baseline", str(tmp_path / "baseline"), "--out", str(out)]
    args += ["--holdout-worlds", "2", "--steps", "4", "--interval", "2", "--draws", "30"]
    with patch.object(compare, "evaluate", wraps=compare.evaluate) as evaluation:
        compare.main(args)
    expected = holdout_pairs(2)
    seeds, keys = zip(*expected, strict=True)
    for call in evaluation.call_args_list:
        agent, env, pairs, epsilon, directory = call.args
        torch.testing.assert_close(pairs, expected)
        assert epsilon == 0.08
        assert env.density == {"standard": 0.0, "rich": 0.05}[directory.parent.name]
        assert directory.name == (agent.voice.mode if agent.voice else "baseline")
    with np.load(out / "pairing.npz") as pairs:
        assert set(pairs.files) == {"seeds", "keys"}
        np.testing.assert_array_equal(pairs["seeds"], seeds)
        np.testing.assert_array_equal(pairs["keys"], torch.stack(keys).numpy())
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary) == {"standard", "rich"}
    for name, result in summary.items():
        _check_density(out / name, result, seeds)
    with pytest.raises(FileExistsError):
        compare.main(args)


def _check_density(directory, result, seeds):
    scores, changes = result["scores"], result["live_minus"]
    assert set(changes) == {"deaf", "mute", "reverse", "invert", "baseline"}
    assert set(scores) == {"live", *changes}
    assert "mutual" not in changes["baseline"]
    assert scores["mute"]["calls"] == scores["deaf"]["heard"] == 0
    with np.load(directory / "live" / "trace.npz") as trace:
        initial = trace["frames"][:, 0, :, :7]
    for mode in scores:
        path = directory / mode
        assert (path / "foraging-replay.npz").exists() == (mode == "live")
        with np.load(path / "trace.npz") as trace:
            np.testing.assert_array_equal(trace["seeds"], seeds)
            np.testing.assert_array_equal(trace["frames"][:, 0, :, :7], initial)
        for field, estimate in changes.get(mode, {}).items():
            assert estimate["delta"] == pytest.approx(scores["live"][field] - scores[mode][field])


def test_older_checkpoints_compare_without_adding_a_call_channel(tmp_path):
    source = tmp_path / "old"
    out = tmp_path / "out"
    checkpoint.save(source, checkpoint.initialize(39), 1)
    args = ["--start", str(source), "--out", str(out), "--extra-food-density", "0"]
    args += ["--holdout-worlds", "2", "--steps", "4", "--interval", "2", "--draws", "30"]
    with pytest.raises(ValueError, match="--baseline"):
        compare.main(args)
    with pytest.raises(ValueError, match="--mismatched"):
        compare.main([*args, "--baseline", str(source), "--mismatched"])
    compare.main([*args, "--baseline", str(source)])
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary) == {"standard"}
    changes = summary["standard"]["live_minus"]
    assert set(changes) == {"baseline"}
    assert "meals" in changes["baseline"] and "mutual" not in changes["baseline"]
    assert all(metric == {"delta": 0, "ci95": [0, 0]} for metric in changes["baseline"].values())
    with np.load(out / "standard/live/foraging-replay.npz") as data:
        assert "signal_channels" not in data
