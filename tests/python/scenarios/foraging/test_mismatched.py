"""Check hearing from independent ordinary worlds without changing the recipients' clocks or actions at birth."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import foraging
from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, rollout, voice
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.mismatched import Mismatched, RecordedVoice, donor_pairs


def _agent():
    weights = torch.randn(voice.WIDTH, generator=torch.Generator().manual_seed(810))
    return replace(checkpoint.initialize(251), lifetime_rate=0.8, voice=voice.Voice(weights))


def test_batch_and_chunk_changes_keep_the_recipient_clocks_and_physical_actions(monkeypatch):
    clocks = []
    hear = RecordedVoice.hear

    def observe_step(voice, obs, step):
        clocks.append(step.tolist())
        return hear(voice, obs, step)

    monkeypatch.setattr(RecordedVoice, "hear", observe_step)
    monkeypatch.setattr(foraging, "MAX_WORLDS", 3)
    monkeypatch.setattr(rollout, "CHUNK_STEPS", 2)
    agent = _agent()
    pairs = foraging.holdout_pairs(5)
    donors = donor_pairs(len(pairs))
    env = Ecosystem(5, 2, 0.05)
    control = Mismatched(env.steps, env.interval, env.density, donors)
    source = env.episodes(agent, donors, 0.8, False)
    live = env.episodes(agent, pairs, 0.8, False)
    replay = control.episodes(agent, pairs, 0.8, False)
    sizes = []
    for (_, recording), (seeds, real), (recipient, result) in zip(source, live, replay, strict=True):
        assert seeds == recipient
        sizes.append(len(seeds))
        torch.testing.assert_close(result["frames"][:, 0], real["frames"][:, 0])
        torch.testing.assert_close(result["actions"][:, 0], real["actions"][:, 0])
        assert result["actions"][..., 6].any()
        alive = result["frames"][..., rollout.FIELDS.index("alive")] > 0
        expected = torch.where(alive[..., None], recording["heard"], 0.0)
        torch.testing.assert_close(result["heard"], expected, atol=0, rtol=0)
    assert sizes == [3, 2]
    assert clocks == [[step] * size for size in sizes for step in range(env.steps)]


def test_donor_seeds_stay_separate_from_larger_holdouts_and_reject_reused_keys():
    larger = foraging.holdout_pairs(512)
    pairs = foraging.holdout_pairs(5)
    donors = donor_pairs(len(pairs))
    assert {seed for seed, _ in donors}.isdisjoint(seed for seed, _ in larger)
    assert len({tuple(key.tolist()) for _, key in donors + larger}) == 517
    agent = _agent()
    for overlap in [(pairs[0][0], donors[0][1]), (donors[0][0], pairs[0][1]), donors[1]]:
        control = Mismatched(4, 2, 0.0, [overlap, *donors[1:]])
        with pytest.raises(ValueError, match="distinct"):
            next(control.episodes(agent, pairs, 0.8, False))


def test_cli_saves_pairs_and_reports_only_the_recipient_scores(tmp_path):
    source, out = tmp_path / "agent", tmp_path / "comparison"
    checkpoint.save(source, _agent(), 1)
    args = ["--start", str(source), "--out", str(out), "--mismatched"]
    args += ["--holdout-worlds", "2", "--steps", "4", "--interval", "2", "--draws", "30"]
    compare.main(args)
    pairs = foraging.holdout_pairs(2)
    with np.load(out / "pairing.npz") as saved:
        for prefix, group in [("", pairs), ("donor_", donor_pairs(len(pairs)))]:
            seeds, keys = zip(*group, strict=True)
            np.testing.assert_array_equal(saved[prefix + "seeds"], seeds)
            np.testing.assert_array_equal(saved[prefix + "keys"], torch.stack(keys).numpy())
    report = json.loads((out / "summary.json").read_text())
    for name in ("standard", "rich"):
        condition = out / name / "mismatched"
        assert not (condition / "foraging-replay.npz").exists()
        with np.load(condition / "scores.npz") as scores:
            np.testing.assert_array_equal(scores["seeds"], [seed for seed, _ in pairs])
        assert "mutual" in report[name]["live_minus"]["mismatched"]
        assert len(report[name]["live_minus"]["mismatched"]["meals"]["ci95"]) == 2
