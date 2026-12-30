"""Verify causal reply counts, matched decisions and single-receipt controls on paired foraging lives."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import foraging
from evolutionary_neural_networks.scenarios.foraging import checkpoint, compare, replies, rollout, voice
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.stage_common import eval_keys


def _decisions(*, simultaneous=False, repeat=False, later=False, spontaneous=False):
    """Small action and observation arrays separate the first receipt from the first return."""
    frames = np.zeros((1, 5, 2, len(rollout.FIELDS)), np.float32)
    frames[..., rollout.FIELDS.index("alive")] = 1
    actions = np.zeros((1, 5, 2, 13), np.float32)
    actions[..., 7] = 1
    heard = np.zeros((1, 5, 2, 3), np.float32)
    t = 3 if later else 1
    actions[0, 0, 0, 6] = 1
    actions[0, t - 1, :, 6] = [1, int(simultaneous)]
    actions[0, t, :, 6] = [int(repeat), -1]
    heard[0, 1:, :, 0] = 0.5 * actions[0, :-1, ::-1, 6]
    heard[0, ..., 1] = heard[0, ..., 0] != 0
    deaf = actions.copy()
    if not spontaneous:
        deaf[0, t, 1, 6] = 0
    blocked = heard.copy()
    blocked[0, t + 1, 0] = 0
    control = actions.copy()
    control[0, t + 1, 0, 0] = 1
    return {
        "live": (frames, actions, heard),
        "deaf": (frames.copy(), deaf, np.zeros_like(heard)),
        "miss_reply": (frames.copy(), control, blocked),
    }


def _check(tmp_path, trials):
    report = replies.ReplyCheck()
    for mode, data in trials.items():
        report.observer(mode)([31000], *data)
    path = tmp_path / "replies.json"
    counts = report.save(path, [31000])
    return counts, json.loads(path.read_text())[0]


def test_repeated_call_does_not_cancel_a_reply_to_a_single_initial_caller(tmp_path):
    counts, row = _check(tmp_path, _decisions(repeat=True))
    assert row["first"]["step"] == 2
    assert row["first"]["listener"] == 1
    assert row["first"]["live"]["call"] == -1
    assert row["first"]["control"]["call"] == 0
    assert row["return"]["listener"] == 0
    assert row["return"]["step"] == 3
    assert row["two_way"]
    assert counts["two_way_simultaneous_returns"] == counts["two_way"] == 1
    assert counts["two_way_changes"]["motion"] == 1
    assert counts["two_way_changes"]["displacement"] == 0
    assert counts["single_listener_two_way"] == counts["single_listener_two_way_changes"]["motion"] == 0
    assert counts["triggered_replies"] == 1 and counts["first_sign_changes"] == 0


@pytest.mark.parametrize("simultaneous", [False, True])
def test_reversing_a_call_is_separate_from_triggering_one(tmp_path, simultaneous):
    trials = _decisions(simultaneous=simultaneous, repeat=simultaneous)
    listener = 0 if simultaneous else 1
    trials["deaf"][1][0, 1, listener, 6] = -trials["live"][1][0, 1, listener, 6]
    counts, row = _check(tmp_path, trials)
    assert "call" in row["first"]["changed"]
    assert counts["first_sign_changes"] == int(not simultaneous)
    assert counts["triggered_replies"] == counts["two_way"] == counts["single_listener_two_way"] == 0


@pytest.mark.parametrize("case", ["simultaneous", "later", "spontaneous"])
def test_a_changed_return_decision_alone_does_not_establish_both_directions(tmp_path, case):
    trials = _decisions(**{case: True}, repeat=case == "simultaneous")
    counts, row = _check(tmp_path, trials)
    assert counts["first_simultaneous"] == int(case == "simultaneous")
    assert counts["later_returns"] == int(case == "later")
    assert not row["triggered_reply"] and not row["two_way"]
    assert counts["return_changes"]["command"] == 1
    assert counts["two_way_changes"]["command"] == 0


def test_separate_command_changes_from_displacement_and_voice(tmp_path):
    trials = _decisions()
    frames, action, _ = trials["miss_reply"]
    action[0, 2, 0, :7] = [0, 1, 0, 0, 1, 0, 1]
    action[0, 2, 0, 7:9] = [0, 1]
    frames[0, 2, 0, rollout.FIELDS.index("end_x")] = 1
    counts, row = _check(tmp_path, trials)
    assert row["return"]["changed"] == ["motion", "aim", "verb", "call"]
    assert counts["two_way_changes"] == dict(command=1, motion=1, aim=1, verb=1, call=1, displacement=1)
    assert counts["single_listener_two_way"] == 1
    assert counts["single_listener_two_way_changes"] == counts["two_way_changes"]


@pytest.mark.parametrize(
    "mode,field,step,agent,channel,error",
    [
        ("deaf", 1, 0, 0, 6, "history"),
        ("miss_reply", 0, 1, 1, 4, "history"),
        ("miss_reply", 0, 2, 0, 5, "bodies"),
        ("miss_reply", 2, 2, 1, 0, "hearing"),
        ("miss_reply", 1, 2, 1, 3, "unaffected"),
        ("live", 1, 0, 0, 6, "previous command"),
    ],
)
def test_reject_a_different_history_or_an_unintended_change(tmp_path, mode, field, step, agent, channel, error):
    trials = _decisions(repeat=True)
    trials[mode][field][0, step, agent, channel] += 1
    with pytest.raises(ValueError, match=error):
        _check(tmp_path, trials)


def test_missing_reply_changes_only_the_selected_ear_across_batches_and_chunks(monkeypatch):
    monkeypatch.setattr(foraging, "MAX_WORLDS", 1)
    monkeypatch.setattr(rollout, "CHUNK_STEPS", 8)
    weights = torch.randn(voice.WIDTH, generator=torch.Generator().manual_seed(810))
    agent = replace(checkpoint.initialize(251), voice=voice.Voice(weights), lifetime_rate=0.8)
    env = Ecosystem(44, 16, 0.0)
    keys = eval_keys(20261228, 16)
    pairs = [(10012, keys[12]), (10010, keys[10])]
    report = replies.ReplyCheck()
    live_layouts, control_layouts = [], []
    for seeds, data in env.episodes(agent, pairs, 1.0, False, layouts=live_layouts):
        report.observer("live")(seeds, *(data[k].numpy() for k in ("frames", "actions", "heard")))
    control = report.control(env)
    active = 0
    for seeds, data in control.episodes(agent, pairs, 1.0, False, layouts=control_layouts):
        event = report.returned[seeds[0]]
        life = replies._Life(*(data[k][0].numpy() for k in ("frames", "actions", "heard")))
        if event.compare(seeds[0], life, "miss_reply") is not None:
            active += 1
            assert not life.heard[event.step, event.slot].any()
    assert active
    assert len(control_layouts) == len(pairs)
    np.testing.assert_array_equal(control_layouts, live_layouts)


def test_compare_includes_silent_worlds_and_reuses_full_paired_scores(tmp_path):
    source, out = tmp_path / "agent", tmp_path / "out"
    agent = checkpoint.initialize(251)
    checkpoint.save(source, replace(agent, voice=voice.Voice(torch.zeros(voice.WIDTH))), 1)
    args = ["--start", str(source), "--out", str(out), "--replies", "--extra-food-density", "0"]
    args += ["--holdout-worlds", "2", "--steps", "4", "--interval", "2", "--draws", "30"]
    compare.main(args)
    report = json.loads((out / "summary.json").read_text())["standard"]
    rows = json.loads((out / "standard/replies.json").read_text())
    assert [row["seed"] for row in rows] == [31000, 31001]
    assert report["replies"]["worlds"] == report["replies"]["unheard"] == 2
    assert report["replies"]["two_way"] == 0
    assert report["live_minus"]["miss_reply"]["meals"] == dict(delta=0, ci95=[0, 0])
    assert report["scores"]["live"] == report["scores"]["miss_reply"]
    checkpoint.save(tmp_path / "old", agent, 1)
    with pytest.raises(ValueError, match="--replies"):
        compare.main(["--start", str(tmp_path / "old"), "--out", str(tmp_path / "invalid"), "--replies"])
