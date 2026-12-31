"""Check mixed foraging checkpoints, body ordering, and the timing and direction of native calls."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import foraging
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    compare,
    context,
    exploration,
    mobility,
    partners,
    search,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.mismatched import Mismatched, RecordedVoice, donor_pairs
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import eval_keys


def _worlds(*indices):
    keys = eval_keys(20261228, 16)
    return [(foraging.EVAL_SEED_BASE + i, keys[i]) for i in indices]


def _models():
    base = replace(
        checkpoint.initialize(251),
        lifetime_rate=0.8,
        responses=torch.zeros(context.VALUED[-1]),
        exploration=torch.zeros(exploration.WIDTH),
    )
    _, first, second = search.Population.create(base).sample(np.random.default_rng(1976), 3)
    return search.policy(base, first), search.policy(base, second)


def _policies(start, partner, baseline, out):
    args = ["--start", str(start), "--partner", str(partner), "--baseline", str(baseline)]
    return compare.policies(compare.options([*args, "--mismatched", "--out", str(out)]))


def test_equal_partners_reproduce_every_field_of_the_shared_policy():
    agent, _ = _models()
    worlds = _worlds(1, 2, 3)
    env = Ecosystem(8, 3, 0.05)
    assert partners.expand(agent, 3) is agent
    _, shared = next(env.episodes(agent, worlds, 0.25, False))
    _, mixed = next(env.episodes(partners.pair(agent, agent), worlds, 0.25, False))
    torch.testing.assert_close(mixed, shared, atol=0, rtol=0)


def test_reversing_checkpoints_swaps_only_the_policy_at_each_spawn(tmp_path, monkeypatch):
    monkeypatch.setattr(foraging, "MAX_WORLDS", 3)
    left, right = _models()
    a, b = tmp_path / "a", tmp_path / "b"
    checkpoint.save(a, left, 1)
    checkpoint.save(b, right, 2)
    worlds = _worlds(3, 7, 9, 10, 13)
    env = Ecosystem(3, 2, 0.0)

    def commands(agent):
        return torch.cat([data["actions"][:, 0] for _, data in env.episodes(agent, worlds, 0.08, False)])

    first, second = commands(left), commands(right)
    assert (first != second).any()
    for start, partner, slot0, slot1 in [(a, b, first, second), (b, a, second, first)]:
        policies = _policies(start, partner, a, tmp_path / "out")
        torch.testing.assert_close(policies["baseline"].voice.weights, left.voice.weights)
        torch.testing.assert_close(commands(policies["live"]), torch.stack((slot0[:, 0], slot1[:, 1]), 1))
        for mode in ("deaf", "mute", "invert", "reverse"):
            assert partners.expand(policies[mode], 3).voice.mode == mode
        assert policies["mismatched"] is policies["live"]


def test_mixed_heads_repeat_in_body_order_and_keep_the_mismatched_recording():
    left, right = _models()
    mixed = partners.pair(left, right)
    expanded = partners.expand(mixed, 3)
    assert partners.expand(expanded, 3) is expanded
    for name in ("feedback", "responses", "exploration"):
        expected = torch.stack((getattr(left, name), getattr(right, name))).repeat(3, 1)
        torch.testing.assert_close(getattr(expanded, name), expected)
    torch.testing.assert_close(
        expanded.voice.weights, torch.stack((left.voice.weights, right.voice.weights)).repeat(3, 1)
    )
    donors = donor_pairs(3)
    env = Ecosystem(4, 2, 0.05)
    _, original = next(env.episodes(mixed, donors, 0.08, False))
    recorded = RecordedVoice.from_live(mixed.voice, original["heard"], env.steps)
    assert partners.expand(replace(mixed, voice=recorded), 3).voice.recording is recorded.recording
    control = Mismatched(env.steps, env.interval, env.density, donors)
    _, replay = next(control.episodes(mixed, _worlds(1, 3, 7), 0.08, False))
    torch.testing.assert_close(replay["heard"], original["heard"], atol=0, rtol=0)


def test_mixed_calls_come_from_the_other_body_in_the_listeners_frame():
    base = replace(checkpoint.initialize(251), lifetime_rate=0.8)
    left, right = [
        replace(base, voice=Voice(torch.randn(WIDTH, generator=torch.Generator().manual_seed(seed))))
        for seed in (810, 811)
    ]
    env = Ecosystem(44, 16, 0.0)
    _, trace = next(env.episodes(partners.pair(left, right), _worlds(12, 10), 1.0, False))
    heard = trace["heard"][:, 1:]
    audible = heard[..., 0] != 0
    assert audible.any()
    emitted = trace["actions"][:, :-1, :, 6].flip(-1)
    torch.testing.assert_close(heard[..., 0][audible].sign(), emitted[audible])
    frames = trace["frames"][:, 1:]
    positions = frames[..., [0, 2]]
    dx, dz = torch.nn.functional.normalize(positions.flip(2) - positions, dim=-1).unbind(-1)
    facing = frames[..., 3].long()
    x, z = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]])[facing].unbind(-1)
    expected = torch.stack((dx * x + dz * z, dz * x - dx * z), -1)
    torch.testing.assert_close(heard[..., 1:][audible], expected[audible])


def test_a_silent_policy_stays_silent_beside_a_calling_policy():
    base = replace(checkpoint.initialize(251), lifetime_rate=0.8)
    silent = replace(base, voice=Voice(torch.zeros(WIDTH)))
    other = replace(base, voice=Voice(torch.randn(WIDTH, generator=torch.Generator().manual_seed(810))))
    mixed = partners.pair(silent, other)
    _, trace = next(Ecosystem(4, 2, 0.0).episodes(mixed, _worlds(1, 3, 7), 1.0, False))
    assert not trace["actions"][:, :, 0, 6].any()
    assert trace["actions"][:, :, 1, 6].any()


def test_reject_incompatible_checkpoint_pairs():
    left, right = _models()
    changed = {**right.genome, "input_w": right.genome["input_w"] + 1}
    for field, change in [
        ("voice", dict(voice=None)),
        ("hearing mode", dict(voice=replace(right.voice, mode="mute"))),
        ("genome", dict(genome=changed)),
        ("action weights", dict(weights=right.weights + 1)),
        ("learning rate", dict(lifetime_rate=0.5)),
        ("feedback", dict(feedback=None)),
        ("responses", dict(responses=torch.zeros(context.WIDTH))),
        ("exploration", dict(exploration=None)),
    ]:
        with pytest.raises(ValueError, match=field):
            partners.pair(left, replace(right, **change))


@pytest.mark.parametrize("slot,field", [(0, "camera_prior"), (1, "prior"), (2, "unknown")])
def test_mixed_comparison_rejects_unknown_arrays_before_evaluation(tmp_path, slot, field):
    left, right = _models()
    paths = [tmp_path / name for name in ("start", "partner", "baseline")]
    for path, agent in zip(paths, (left, right, left), strict=True):
        checkpoint.save(path, agent, 1)
    archive = paths[slot] / "values.npz"
    with np.load(archive) as data:
        payload = dict(data)
    np.savez(archive, **payload, **{field: np.ones(1)})
    with pytest.raises(ValueError, match=field):
        _policies(*paths, tmp_path / "out")


def test_seasonal_worlds_keep_each_partners_speed_readout():
    base, _ = _models()
    left = replace(base, steering=torch.zeros(steering.WIDTH), mobility_weights=torch.zeros(mobility.WIDTH))
    right = replace(left, mobility_weights=torch.zeros(mobility.WIDTH))
    right.mobility_weights[0] = -1
    pair = partners.pair(left, right)
    trial = climate.Trial(climate.Climate(8), years=1, habitat="wind_plain")
    actual = climate.collect(pair, trial, 4611, 3, detail=False, record=True)
    expected = climate.collect(partners.expand(pair, 3), trial, 4611, 3, detail=False, record=True)
    for field in ("track", "actions", "pose"):
        np.testing.assert_array_equal(actual[field], expected[field])
    assert actual["actions"][:, :, 0, 1:4].any()
    assert not actual["actions"][:, :, 1, 1:4].any()
