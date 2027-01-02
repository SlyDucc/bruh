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
    plastic_readout,
    rollout,
    search,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.foraging.weather import Climate
from evolutionary_neural_networks.scenarios.world import rollout as world_rollout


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


def test_immutable_matrices_stay_per_candidate_only_on_supported_rollouts(monkeypatch):
    agent = _parent()
    family = lineage.Family.sample(agent, 37, 3).compact()
    _, batch = family.broadcast(5, 2, share_projection=True)
    bank = batch["shared_projection"]
    assert bank.inputs.shape == (3, 256, 553) and bank.hidden.shape == (3, 1, 256, 256)
    assert "input_w" not in batch and "layer_w" not in batch
    assert batch["input_bias"].shape == (15, 2, 256)
    monkeypatch.setattr(world_rollout, "_can_compile_cuda", lambda: True)
    assert not world_rollout.can_share_projection(agent.brain, torch.device("cpu"))
    assert world_rollout.can_share_projection(agent.brain, torch.device("cuda"))
    for setting in ("plastic_layers", "input_rules"):
        changed = type(agent.brain)(replace(agent.brain.config, **{setting: True}))
        assert not world_rollout.can_share_projection(changed, torch.device("cuda"))
    monkeypatch.setattr(world_rollout, "_can_compile_cuda", lambda: False)
    assert not world_rollout.can_share_projection(agent.brain, torch.device("cuda"))


@pytest.mark.parametrize("plastic", [True, False])
def test_training_siblings_replay_their_individual_actions(plastic, tmp_path):
    ancestor = _parent()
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
