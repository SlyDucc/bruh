"""Check the growing brain's hidden projection, recurrent readout, and input-specific learning."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.config import add_residual_layers
from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs, matter_brain_config
from evolutionary_neural_networks.tensors import tree_stack

KEY = randomness.key(31)


def test_default_projection_keeps_plastic_storage_independent_of_sensor_count():
    config = matter_brain_config()
    assert config.projection_width == 256 and config.residual_layers == 1
    assert BrainConfig.from_dict(config.to_dict()) == config
    assert replace(config, residual_layers=0) == matter_brain_config(residual_layers=0)
    assert matter_brain_config(architecture="gru").projection_width == 0
    for extra in (0, 100):
        brain = GrowingBrain(replace(config, scalar_inputs=config.scalar_inputs + extra))
        assert (brain.n_in, brain.n_nodes, brain.m) == (124 + extra, 256, 77)
        genome = brain.init(KEY, None, None)
        carry = brain.initialize_carry(KEY, None)
        assert genome["input_w"].shape == (256, 553 + extra)
        assert genome["layer_w"].shape == (1, 256, 256)
        assert genome["layer_gate"].tolist() == [1.0]
        assert genome["layer_count"].dtype == torch.int64 and genome["layer_count"].item() == 1
        assert genome["w0"].shape == genome["conn_mask"].shape == carry["e"].shape == (77, 256)
        assert carry["last_pre"].shape == (256,)
        assert not genome["node_mask"][:64].any()
        assert not genome["conn_mask"][:64].any()
        assert genome["conn_mask"][64:].sum() == 16


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_fresh_projected_brain_applies_each_hidden_matrix_before_the_readout(depth):
    config = matter_brain_config(spatial_cells=0, scalar_inputs=1, hidden_layers=depth)
    brain = GrowingBrain(config)
    obs = BrainObs.zeros(config).replace(scalar=torch.tensor([0.75]))
    genome = brain.init(KEY, None, obs)
    carry = brain.initialize_carry(KEY, None)
    features = torch.tanh(genome["input_w"][:, config.grid_inputs] * obs.scalar[0] + genome["input_bias"])
    for index in range(depth):
        features = torch.tanh(genome["layer_w"][index] @ features)
    _, updated = brain.apply(genome, carry, obs)
    torch.testing.assert_close(updated["last_pre"], features)


def test_projection_feeds_the_plastic_readout_and_only_active_state_returns():
    config = matter_brain_config(
        spatial_cells=0,
        scalar_inputs=1,
        hidden_max=2,
        n_outputs=1,
        projection_width=2,
        hormones=0,
        residual_layers=0,
        camera=False,
    )
    brain = GrowingBrain(config)
    obs = BrainObs.zeros(config).replace(scalar=torch.tensor([0.4]))
    genome = brain.init(KEY, None, obs)
    genome["input_w"][:] = torch.tensor([[1.0, 2.0, 5.0, 0.0], [0.0, 0.0, 3.0, 1.0]])
    genome["input_bias"][:] = torch.tensor([-0.25, 0.1])
    genome["node_mask"][0] = 1
    genome["conn_mask"].fill_(1)
    genome["w0"][:] = torch.tensor([[0.5, 0.0], [1.0, 1.0], [1.0, -1.0]])
    genome["abcde"].zero_()
    genome["abcde"][1] = 1.0
    genome["retain"].zero_()
    genome["oja"].zero_()
    genome["log_noise"].fill_(-torch.inf)
    genome["log_decay"].fill_(-torch.inf)
    carry = brain.initialize_carry(KEY, None)
    carry["state"][:] = torch.tensor([0.2, 1.0, 0.3])
    action, carry = brain.apply(genome, carry, obs)
    features = torch.tanh(torch.tensor([0.55, 0.4]))
    torch.testing.assert_close(carry["last_pre"], features)
    state = torch.tanh(genome["w0"] @ features) * genome["node_mask"]
    torch.testing.assert_close(carry["state"], state)
    torch.testing.assert_close(action.logits, state[-1:])
    torch.testing.assert_close(carry["e"], features * genome["node_mask"][:, None])

    _, updated = brain.apply(genome, carry, obs.replace(reward_delta=torch.tensor(8.0)))
    expected = carry["w"] + 0.1 * torch.tanh(torch.tensor(1.0)) * carry["e"]
    torch.testing.assert_close(updated["w"], expected)
    projected = genome["input_w"] @ torch.cat((obs.scalar, state)) + genome["input_bias"]
    torch.testing.assert_close(updated["last_pre"], torch.tanh(projected))


def test_added_closed_layers_preserve_actions_and_learning():
    config = matter_brain_config(input_rules=True)
    shallow, deep = (GrowingBrain(replace(config, residual_layers=depth)) for depth in (0, 2))
    obs = BrainObs.zeros(config).replace(scalar=torch.ones(config.scalar_inputs))
    base = shallow.init(KEY, None, obs)
    extended = add_residual_layers(base, 2)
    torch.testing.assert_close(extended["layer_w"], torch.eye(256).repeat(2, 1, 1))
    torch.testing.assert_close(extended["layer_gate"], torch.zeros(2))
    a, b = (brain.initialize_carry(KEY, None) for brain in (shallow, deep))
    for reward in (0.0, 8.0, -4.0):
        obs = obs.replace(reward_delta=torch.tensor(reward))
        action, a = shallow.apply(base, a, obs)
        other, b = deep.apply(extended, b, obs)
        torch.testing.assert_close((other.logits, b), (action.logits, a), rtol=0, atol=0)


@pytest.mark.parametrize("projected", [False, True])
def test_only_inherited_prefix_changes_decisions_in_a_mixed_batch(projected):
    config = matter_brain_config(
        spatial_cells=0,
        scalar_inputs=1,
        hidden_max=0,
        n_outputs=1,
        projection_width=int(projected),
        residual_layers=2,
        hormones=0,
    )
    brain = GrowingBrain(config)
    obs = BrainObs.zeros(config).replace(scalar=torch.tensor([0.5]))
    genome = brain.init(KEY, None, obs)
    genome["log_noise"].fill_(-torch.inf)
    genome["log_decay"].fill_(-torch.inf)
    genome["w0"][0, 0] = 1.0
    genome["layer_gate"].fill_(0.75)
    genome["layer_w"].fill_(2.0)
    if projected:
        genome["input_w"].fill_(1.0)
    batch = tree_stack([genome] * 3)
    batch["layer_count"] = torch.arange(3)
    batch["layer_w"][0].fill_(torch.nan)
    batch["layer_gate"][1, 1] = torch.nan
    carry = brain.initialize_carry(KEY, None)
    action, _ = torch.vmap(brain.apply, in_dims=(0, None, None))(batch, carry, obs)
    drive = torch.tanh(obs.scalar) if projected else obs.scalar
    expected = [torch.tanh(drive)]
    for _ in range(2):
        drive = (0.25 if projected else 1.0) * drive + 0.75 * torch.tanh(2 * drive)
        expected.append(torch.tanh(drive))
    torch.testing.assert_close(action.logits, torch.stack(expected))
    del genome["layer_count"]
    full, _ = brain.apply(genome, carry, obs)
    torch.testing.assert_close(full.logits, expected[-1])


@pytest.mark.parametrize("slots", [0, 2])
def test_rule_offsets_follow_dominant_inputs_through_a_mixing_layer(slots):
    config = matter_brain_config(
        spatial_cells=1,
        spatial_channels=1,
        scalar_inputs=1,
        retina=False,
        input_rules=True,
        camera=False,
        projection_width=2,
        hidden_max=0,
        n_outputs=1,
        residual_layers=1,
    )
    brain = GrowingBrain(config, float_slots=slots)
    obs = BrainObs.zeros(config).replace(spatial=torch.tensor([[0.25]]), scalar=torch.tensor([1.0]))
    genome = brain.init(KEY, None, obs)
    genome["input_w"][:] = torch.tensor([[2.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    genome["layer_w"][0] = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    genome["abcde"].zero_()
    genome["rule_offset"][3, 3] = 1.0
    carry = brain.initialize_carry(KEY, None)
    for gate, expected in [(0.0, [1.0, 0.0]), (1.0, [0.0, 1.0])]:
        genome["layer_gate"].fill_(gate)
        _, updated = brain.apply(brain.prepare(genome), carry, obs)
        trace = updated["syn_e"] if slots else updated["e"][0]
        torch.testing.assert_close(trace, torch.tensor(expected))
