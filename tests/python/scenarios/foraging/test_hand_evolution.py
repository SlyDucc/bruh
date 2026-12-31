"""Verify transfer, evolution and playback of the optional continuous hand controls."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    hand,
    lineage,
    partners,
    search,
    seasonal,
    steering,
    variation,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _parent():
    agent = checkpoint.initialize(37)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )


def _new():
    return replace(
        _parent(), steering=torch.zeros(steering.WIDTH), reach_memory=True, hand_alignment=torch.zeros(hand.WIDTH)
    )


def _options(start, out, *extra):
    return seasonal.parse_args(["--start", str(start), "--out", str(out), *extra])


def test_continuous_controls_are_independent_and_inherited(tmp_path):
    source = tmp_path / "before"
    checkpoint.save(source, _parent(), 0)
    folder = tmp_path / "after"
    old = seasonal._founder(_options(source, folder))
    assert not old.reach_memory and old.hand_alignment is None
    for option in ("--reach-memory", "--hand-alignment"):
        with pytest.raises(ValueError, match="continuous"):
            seasonal._founder(_options(source, folder, option))
    memory = seasonal._founder(_options(source, folder, "--continuous", "--reach-memory"))
    assert memory.reach_memory and memory.hand_alignment is None
    aim = seasonal._founder(_options(source, folder, "--continuous", "--hand-alignment"))
    assert not aim.reach_memory and not aim.hand_alignment.any()
    donor = replace(aim, reach_memory=True, hand_alignment=torch.linspace(0, 1, hand.WIDTH))
    checkpoint.save(folder, donor, 1)
    partners.check_checkpoint(folder)
    assert joint_catalog.readouts(folder / "values.npz")[1] is None
    args = _options(folder, tmp_path / "next")
    loaded = seasonal._founder(args)
    assert args.hand_alignment and args.reach_memory and loaded.reach_memory
    assert torch.equal(loaded.hand_alignment, donor.hand_alignment)
    with pytest.raises(ValueError, match="reach memory"):
        partners.pair(aim, loaded)
    pair = partners.expand(partners.pair(replace(aim, reach_memory=True), loaded), 3)
    assert torch.equal(pair.hand_alignment, torch.stack([aim.hand_alignment, loaded.hand_alignment] * 3))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("hand_alignment", [0] * (hand.WIDTH + 1), "hand_alignment"),
        ("hand_alignment", [1.1] * hand.WIDTH, "hand_alignment"),
        ("hand_alignment", [-0.1] * hand.WIDTH, "hand_alignment"),
        ("hand_alignment", [np.nan] * hand.WIDTH, "hand_alignment"),
        ("reach_memory", [True], "reach memory"),
        ("reach_memory", 1, "reach memory"),
        ("steering", None, "continuous steering"),
    ],
)
def test_invalid_hand_settings_rejected(tmp_path, key, value, message):
    source = tmp_path / "test"
    checkpoint.save(source, _new(), 0)
    path = source / "values.npz"
    with np.load(path) as archive:
        fields = dict(archive)
    if value is None:
        fields.pop(key)
    else:
        fields[key] = value
    np.savez(path, **fields)
    with pytest.raises(ValueError, match=message):
        checkpoint.initialize(0, source)
    if value is None or np.shape(value) not in ((), (hand.WIDTH,)):
        assert joint_catalog.readouts(path)[1]


def test_focused_aim_changes_one_verb_and_keeps_every_other_parent_readout():
    parent = _new()
    family = lineage.Family.sample(parent, 190, 7, context_mutation=1.8)
    repeat = lineage.Family.sample(parent, 190, 7, context_mutation=1.8)
    for group in (family, repeat):
        variation.focus_hand(group, 190, 1.8, children=6, reserved=2)
    assert torch.equal(family.alignment, repeat.alignment)
    assert not family.alignment[[0, 1, 3]].any()
    assert (family.alignment[5] > 0).sum() == 1
    assert ((family.alignment >= 0) & (family.alignment <= 1)).all()
    for rows in (*tree_leaves(family.brains), family.rates, family.action, family.motors, family.values):
        assert torch.equal(rows[0], rows[5])
    donor = family.member(5)
    assert torch.equal(donor.hand_alignment, family.alignment[5])
    paired = family.with_reference(donor, keep_parent=True)
    assert torch.equal(paired.member(0).hand_alignment, donor.hand_alignment)
    assert torch.equal(paired.member(1).hand_alignment, parent.hand_alignment)
    with pytest.raises(ValueError, match="reach memory"):
        family.with_reference(replace(parent, reach_memory=False))
    broadcast, _ = paired.broadcast(2, 2)
    assert broadcast.reach_memory
    assert torch.equal(broadcast.hand_alignment, paired.alignment.repeat(2, 1).repeat_interleave(2, dim=0))
    shared = climate._decision_readouts(donor, 4)
    assert torch.equal(shared.hand_alignment, donor.hand_alignment.repeat(4, 1))


def test_all_verbs_eligible_for_a_focused_aim_change():
    family = lineage.Family.sample(_new(), 77, 3, context_mutation=1.8)
    touched = torch.zeros(hand.WIDTH, dtype=torch.bool)
    for seed in range(64):
        variation.focus_hand(family, seed, 1.8, children=2, reserved=0)
        assert (family.alignment[1] > 0).sum() == 1
        touched |= family.alignment[1] > 0
    assert touched.all()


@pytest.mark.parametrize(("children", "reserved", "expected"), [(0, 0, None), (4, 1, 3), (4, 2, None), (5, 2, 5)])
def test_donor_recheck_and_responses_keep_their_own_rows(children, reserved, expected):
    parent = _new()
    family = lineage.Family.sample(parent, 13, children + 2, context_mutation=1.8)
    original = family.alignment.clone()
    variation.focus_hand(family, 13, 1.8, children=children, reserved=reserved)
    changed = torch.where((original != family.alignment).any(1))[0].tolist()
    assert changed == ([] if expected is None else [expected])
    paired = family.with_reference(parent, keep_parent=True)
    assert not paired.alignment[:2].any()
    if expected is not None:
        assert torch.equal(paired.alignment[expected + 1], family.alignment[expected])


def test_short_seasonal_run_can_reopen_its_recorded_actions(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    checkpoint.save(source, replace(_new(), hand_alignment=torch.linspace(0, 1, hand.WIDTH)), 2)
    args = _options(
        source,
        out,
        "--worlds",
        "2",
        "--fresh-archive",
        "--children",
        "2",
        "--context-mutation",
        "1.8",
        "--generations",
        "2",
        "--every",
        "2",
        "--period",
        "4",
        "--years",
        "1",
        "--validation",
        "1",
        "--holdout",
        "2",
    )
    seasonal.fit(args, [])
    saved = out / "winner"
    assert checkpoint.initialize(0, saved).reach_memory
    item = joint_catalog.describe(saved)
    assert item["preview_type"] == "recorded"
    replay = joint.load(item, 1)
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
    assert replay.status()["step"] == 4
