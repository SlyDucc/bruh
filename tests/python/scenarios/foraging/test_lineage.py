"""Verify the link between a growing genome, its inherited readout and the learning of each sibling."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    context,
    lineage,
    memory,
    plastic_readout,
    rollout,
    search,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.foraging.weather import Climate


def _parent():
    agent = checkpoint.initialize(112)
    return replace(
        agent,
        weights=torch.linspace(-0.4, 0.4, len(agent.weights)),
        lifetime_rate=0.67,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        responses=torch.zeros(context.VISUAL_WIDTH),
    )


def test_inherited_columns_follow_new_active_indices(tmp_path):
    parent = _parent()
    family = lineage.Family.sample(parent, 142, 3)
    assert torch.equal(parent.weights, family.member(0).weights)
    assert torch.equal(parent.genome["layer_w"], family.member(0).genome["layer_w"])
    family.brains["node_mask"][1, 0] = 1
    child = family.member(1)
    assert child.policy.active.numel() == 1 + parent.policy.active.numel()
    assert not torch.equal(child.genome["layer_w"], parent.genome["layer_w"])
    assert not torch.equal(child.genome["abcde"], parent.genome["abcde"])
    assert not torch.equal(child.genome["input_w"], parent.genome["input_w"])
    assert not torch.equal(parent.responses, child.responses)
    assert child.lifetime_rate != parent.lifetime_rate
    path = tmp_path / "child"
    checkpoint.save(path, child, 1)
    stored = checkpoint.initialize(0, path)
    torch.testing.assert_close(stored.weights, child.weights)
    assert torch.equal(stored.policy.active, child.policy.active)
    assert stored.lifetime_rate == child.lifetime_rate


def test_compact_rollout_keeps_the_mutable_genomes_separate_and_aligned():
    parent = _parent()
    family = lineage.Family.sample(parent, 142, 3)
    family.brains["conn_mask"][1].zero_()
    family.brains["conn_mask"][2, -1, :37] = 1
    compact = family.compact()
    assert compact.parent.brain.slots >= 37
    assert not family.parent.brain.slots and "syn" not in family.brains
    assert "conn_mask" in family.member(1).genome and "w0" in family.member(1).genome
    current, params = compact.broadcast(2, 2)
    assert current.brain is compact.parent.brain
    assert not params["syn"]["on"][1::3].any()
    for i in range(3):
        packed = compact.parent.brain.prepare({k: v[i] for k, v in family.brains.items()}, dense_drive=True)
        for field in ("src", "dst", "w0", "on"):
            tensor = params["syn"][field][i::3]
            assert torch.equal(tensor, packed["syn"][field].expand_as(tensor))
        assert torch.equal(params["input_w"][i::3], family.brains["input_w"][i].expand_as(params["input_w"][i::3]))
    brain, one = rollout.compact(parent.brain, parent.genome)
    assert brain.slots > 0 and "dense_index" in one
    assert rollout.compact(brain, one)[1] is one


@pytest.mark.parametrize(("plastic", "continuous"), [(True, False), (False, False), (False, True)])
def test_training_siblings_replay_their_individual_actions(plastic, continuous, tmp_path):
    ancestor = _parent()
    if continuous:
        ancestor = replace(ancestor, steering=torch.linspace(-1, 1, steering.WIDTH))
    if plastic:
        ancestor = replace(ancestor, local_rule=torch.zeros(plastic_readout.width(ancestor.brain)))
    family = lineage.Family.sample(ancestor, 766, 3)
    family.brains["node_mask"][1, 0] = 1
    trial = climate.Trial(Climate(12), years=1, crop_range=(20, 80) if not plastic else None)
    packed = lineage.simulate(family, trial, 201, 2, detail=True)
    for i in range(len(family.action)):
        path = tmp_path / f"g{i:04d}"
        checkpoint.save(path, family.member(i), i)
        reference = climate.collect(checkpoint.initialize(0, path), trial, 201, 2)
        for name in ("track", "actions", "target", "counts"):
            np.testing.assert_array_equal(packed[name][:, i], reference[name])


def test_the_reference_and_each_child_keep_their_own_steering():
    parent, other = (replace(_parent(), steering=torch.full((steering.WIDTH,), value)) for value in (0.5, -0.25))
    family = lineage.Family.sample(parent, 142, 2)
    assert torch.equal(family.member(0).steering, parent.steering)
    assert not torch.equal(family.member(1).steering, parent.steering)
    assert torch.equal(family.with_reference(other).member(0).steering, other.steering)


def test_the_local_rule_changes_actions_only_when_it_is_not_zero():
    parent = _parent()
    trial = climate.Trial(Climate(48), years=1)
    width = plastic_readout.width(parent.brain)
    plain = climate.collect(parent, trial, 201, 2)["actions"]
    unused, learned = (
        climate.collect(replace(parent, local_rule=torch.full((width,), value)), trial, 201, 2)["actions"]
        for value in (0.0, 3.0)
    )
    np.testing.assert_array_equal(plain, unused)
    assert not np.array_equal(plain, learned)


def test_each_sibling_learns_at_its_own_rate():
    stats = torch.tensor([[[10.0, 1.0]] * 9] * 2)
    cmd = torch.zeros(2, 13)
    still, learn = torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool)
    _, after = memory._baseline(stats, cmd, still, torch.zeros(2), learn, torch.tensor([0.25, 0.5]))
    assert after[:, 0, 0].tolist() == [7.5, 5.0]


def test_a_score_counts_only_the_energy_of_survivors():
    track = np.zeros((1, 2, 2, len(climate.FIELDS)), dtype=np.float32)
    track[..., climate.FIELDS.index("after_energy")] = 80
    track[..., climate.FIELDS.index("health")] = 7
    track[0, 0, :, climate.FIELDS.index("survived")] = 1
    track[0, 1, 0, climate.FIELDS.index("survived")] = 1
    assert climate.scores(track).tolist() == [60.0]
