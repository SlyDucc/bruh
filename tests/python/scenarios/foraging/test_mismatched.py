"""Check hearing from independent ordinary worlds without changing the recipients' clocks or actions at birth."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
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
    live_layouts, control_layouts = [], []
    source = env.episodes(agent, donors, 0.8, False)
    live = env.episodes(agent, pairs, 0.8, False, layouts=live_layouts)
    replay = control.episodes(agent, pairs, 0.8, False, layouts=control_layouts)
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
    assert len(control_layouts) == len(pairs)
    np.testing.assert_array_equal(control_layouts, live_layouts)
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


def test_manual_habitat_mix_checks_each_donor_before_play():
    agent = _agent()
    pairs = foraging.holdout_pairs(2)
    donors = donor_pairs(len(pairs))
    # The first donor lands on a different entry with the same habitat. Only the second one is invalid.
    control = Mismatched(4, 2, 0.0, donors, habitat="forest,forest,wetland")
    with pytest.raises(ValueError, match="World 31001.*same habitat"):
        next(control.episodes(agent, pairs, 0.08, False))
    matched = replace(control, donors=donor_pairs(len(pairs), offset=1))
    seeds, mixed = next(matched.episodes(agent, pairs, 0.08, False))
    assert seeds == [31000, 31001]
    for i, habitat in enumerate(("forest", "wetland")):
        scene = replace(matched, habitat=habitat, donors=[matched.donors[i]])
        _, single = next(scene.episodes(agent, [pairs[i]], 0.08, False))
        for field in ("frames", "actions", "heard"):
            torch.testing.assert_close(single[field][0], mixed[field][i], atol=0, rtol=0)


def test_cli_saves_pairs_and_reports_only_the_recipient_scores(tmp_path, monkeypatch):
    built, spawned = set(), set()
    build = EnvironmentMix.build
    spawn = foraging.spawn_pos

    def track_world(mix, grid, chem, seed):
        built.add((mix.names, mix.extra_food_density, seed))
        return build(mix, grid, chem, seed)

    def track_spawn(cells, chem, count, layout, seed):
        spawned.add((layout, seed))
        return spawn(cells, chem, count, layout, seed)

    monkeypatch.setattr(EnvironmentMix, "build", track_world)
    monkeypatch.setattr(foraging, "spawn_pos", track_spawn)
    source, out = tmp_path / "agent", tmp_path / "comparison"
    checkpoint.save(source, _agent(), 1)
    args = ["--start", str(source), "--out", str(out), "--mismatched"]
    args += ["--habitat", "valleys", "--spawn", "cluster", "--extra-food-density", "0.02", "--replies"]
    args += ["--holdout-worlds", "2", "--steps", "4", "--interval", "2", "--draws", "30"]
    compare.main(args)
    pairs = foraging.holdout_pairs(2)
    donors = donor_pairs(len(pairs))
    assert built == {(("valleys",), density, seed) for density in (0.0, 0.02) for seed, _ in pairs + donors}
    assert spawned == {("cluster", seed) for seed, _ in pairs + donors}
    with np.load(out / "pairing.npz") as saved:
        for prefix, group in [("", pairs), ("donor_", donors)]:
            seeds, keys = zip(*group, strict=True)
            np.testing.assert_array_equal(saved[prefix + "seeds"], seeds)
            np.testing.assert_array_equal(saved[prefix + "keys"], torch.stack(keys).numpy())
    report = json.loads((out / "summary.json").read_text())
    for name, density in [("standard", 0.0), ("rich", 0.02)]:
        row = report[name]
        assert (row["habitat"], row["spawn"], row["density"]) == ("valleys", "cluster", density)
        assert row["replies"]["worlds"] == len(pairs)
        condition = out / name / "mismatched"
        assert not (condition / "foraging-replay.npz").exists()
        with np.load(condition / "scores.npz") as scores:
            np.testing.assert_array_equal(scores["seeds"], [seed for seed, _ in pairs])
        assert "mutual" in row["live_minus"]["mismatched"]
        assert len(row["live_minus"]["mismatched"]["meals"]["ci95"]) == 2
