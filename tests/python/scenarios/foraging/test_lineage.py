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
    search,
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
