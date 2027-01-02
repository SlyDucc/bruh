"""Check how inherited residual layers change a growing brain's decision."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs, matter_brain_config
from evolutionary_neural_networks.tensors import tree_stack


def test_residual_layer_config_round_trip_and_legacy_default():
    config = matter_brain_config()
    saved = config.to_dict()
    assert config.residual_layers == saved["GROW_HIDDEN_LAYERS"] == 1
    assert config.projection_width == saved["GROW_PROJECTION_WIDTH"] == 256
    assert BrainConfig.from_dict(saved) == config
    del saved["GROW_HIDDEN_LAYERS"]
    del saved["GROW_PROJECTION_WIDTH"]
    del saved["GROW_CAMERA"]
    del saved["GROW_CAMERA_GRID"]
    assert BrainConfig.from_dict(saved) == replace(
        config, residual_layers=0, projection_width=0, camera=False, camera_grid=False
    )
    with pytest.raises(ValueError):
        replace(config, residual_layers=-1)
    with pytest.raises(TypeError):
        replace(config, residual_layers=True)
    with pytest.raises(ValueError):
        replace(config, architecture="gru")


def test_matter_layer_defaults_respect_architecture_and_explicit_depth():
    assert matter_brain_config(GROW_ARCHITECTURE="gru").residual_layers == 0
    assert matter_brain_config(GROW_RESIDUAL_LAYERS=0).residual_layers == 0
    assert matter_brain_config(residual_layers=3).residual_layers == 3
    with pytest.raises(ValueError):
        matter_brain_config(architecture="gru", residual_layers=2)


def test_closed_layers_preserve_genes_actions_and_learning():
    config = matter_brain_config(hidden_max=3, n_outputs=2, residual_layers=2, projection_width=0)
    base = GrowingBrain(replace(config, residual_layers=0))
    layered = GrowingBrain(config)
    key = randomness.key(31)
    obs = BrainObs.zeros(config)
    obs = obs.replace(spatial=torch.ones_like(obs.spatial), scalar=torch.ones_like(obs.scalar))
    original = base.init(key, None, obs)
    genome = layered.init(key, None, obs)
    assert genome.keys() == original.keys() | {"layer_w", "layer_gate", "layer_count"}
    assert genome["layer_count"] == 2
    assert not {"layer_w", "layer_gate", "layer_count"} & original.keys()
    torch.testing.assert_close({k: genome[k] for k in original}, original, rtol=0, atol=0)
    torch.testing.assert_close(genome["layer_w"], torch.eye(5).repeat(2, 1, 1))
    torch.testing.assert_close(genome["layer_gate"], torch.zeros(2))
    genome["layer_w"][0, 0, 0] = 3
    assert genome["layer_w"][1, 0, 0] == 1

    a = base.initialize_carry(key, None)
    b = layered.initialize_carry(key, None)
    for reward in (0.0, 8.0, -4.0):
        obs = obs.replace(reward_delta=torch.tensor(reward))
        action, a = base.apply(original, a, obs)
        other, b = layered.apply(genome, b, obs)
        torch.testing.assert_close((other.logits, b), (action.logits, a), rtol=0, atol=0)


def test_layer_does_not_transform_hormone_bias_or_noise():
    config = matter_brain_config(hidden_max=0, n_outputs=1, hormones=1, residual_layers=1, projection_width=0)
    brain = GrowingBrain(config)
    key = randomness.key(7)
    obs = BrainObs.zeros(config).replace(reward_delta=torch.tensor(8.0))
    genome = brain.init(key, None, obs)
    genome["hormone_m_emit"].fill_(1)
    genome["hormone_rec_bias"].fill_(1)
    _, carry = brain.apply(genome, brain.initialize_carry(key, None), obs)

    closed, updated = brain.apply(genome, carry, obs)
    assert updated["hormones"].item() > 0
    assert closed.logits.item() != 0
    genome["layer_gate"].fill_(1)
    opened, _ = brain.apply(genome, carry, obs)
    torch.testing.assert_close(opened.logits, closed.logits, rtol=0, atol=0)


@pytest.mark.parametrize(("levels", "slots"), [(0, 0), (0, 4), (4, 0), (4, 4)])
def test_two_layers_relay_through_an_active_hidden_node_in_one_decision(levels, slots):
    config = BrainConfig(
        spatial_cells=0,
        scalar_inputs=1,
        hidden_max=1,
        n_outputs=2,
        residual_layers=2,
        lifetime_rigl=False,
        synapse_levels=levels,
        synapse_slots=slots if levels else 0,
    )
    brain = GrowingBrain(config, float_slots=0 if levels else slots)
    key = randomness.key(3)
    obs = BrainObs.zeros(config).replace(scalar=torch.ones(1))
    genome = brain.init(key, None, obs)
    genome["log_noise"].fill_(-torch.inf)
    genome["log_decay"].fill_(-torch.inf)
    genome["retain"].zero_()
    genome["w0"][1:, 0] = torch.tensor([0.5, 0.25])
    genome["layer_gate"][:] = torch.tensor([0.75, -0.5])
    genome["layer_w"].zero_()
    genome["layer_w"][0, 0, 1] = 2
    genome["layer_w"][1, 2, 0] = 1
    dormant = brain.prepare(genome)
    active = brain.prepare({**genome, "node_mask": torch.ones(brain.m)})
    carry = brain.initialize_carry(key, None)
    action, updated = torch.vmap(brain.apply, in_dims=(0, None, None))(tree_stack([dormant, active]), carry, obs)

    hidden = 0.75 * torch.tanh(torch.tensor(1.0))
    target = 0.25 - 0.5 * torch.tanh(hidden)
    expected = torch.tanh(torch.tensor([[0.0, 0.5, 0.25], [hidden, 0.5, target]]))
    torch.testing.assert_close(updated["state"], expected)
    torch.testing.assert_close(action.logits, expected[:, 1:])
