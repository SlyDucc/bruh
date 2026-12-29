"""Check projected plastic links when the recurrent state is wider than the projection."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain, enforce_masks, network_size
from evolutionary_neural_networks.brains.growing.config import active_layers, add_residual_layers, config_for_genome
from evolutionary_neural_networks.brains.growing.synapses_list import list_size
from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs
from evolutionary_neural_networks.tensors import tree_stack


def _projected(**settings):
    return BrainConfig(
        residual_layers=1,
        projection_width=2,
        hidden_max=3,
        n_outputs=1,
        init_conns=1,
        retina=True,
        retina_evolve=True,
        retina_init_channels=1,
        spatial_cells=1,
        scalar_inputs=1,
        **settings,
    )


def test_projected_counts_only_charge_links_to_active_rows():
    brain = GrowingBrain(_projected())
    g = brain.init(randomness.key(2), None, None)
    g["conn_mask"].fill_(1)
    g["node_mask"].zero_()
    batch = tree_stack([g, g])
    batch["node_mask"][1, 0] = 1
    sizes = list_size(batch["node_mask"], batch["conn_mask"], 1, projected=True)
    torch.testing.assert_close(sizes, (torch.tensor([2, 4]), torch.tensor([0, 1])))

    clean = enforce_masks(batch, n_out=1, n_spatial=1)
    torch.testing.assert_close(network_size(clean, 1), (torch.tensor([2.0, 4.0]), torch.tensor([0.0, 1.0])))
    assert clean["conn_mask"][:, -1].all()
    assert not clean["conn_mask"][:, 1:3].any()


@pytest.mark.parametrize("levels", [0, 4])
def test_projected_sparse_and_dense_learn_from_features(levels):
    cfg = _projected(synapse_levels=levels, lifetime_rigl=False)
    dense = GrowingBrain(cfg)
    sparse = GrowingBrain(replace(cfg, synapse_slots=2)) if levels else GrowingBrain(cfg, float_slots=2)
    key = randomness.key(2)
    g = dense.init(key, None, None)
    g["conn_mask"].fill_(1)
    g["w0"].fill_(0.25)
    g["input_w"].zero_()
    g["input_w"][:, 2] = torch.tensor([0.5, 1.0])
    g["abcde"].zero_()
    g["abcde"][1].fill_(1)
    g["log_noise"].fill_(-torch.inf)
    g["log_decay"].fill_(-torch.inf)
    g["log_eta"].zero_()
    g["oja"].zero_()
    packed = sparse.prepare(g)
    a = dense.initialize_carry(key, None)
    b = sparse.initialize_carry(key, None)
    obs = BrainObs.zeros(cfg).replace(scalar=torch.ones(1), reward_delta=torch.tensor(8.0))
    for _ in range(2):
        left, a = dense.apply(g, a, obs)
        right, b = sparse.apply(packed, b, obs)
        torch.testing.assert_close(left.logits, right.logits)
        torch.testing.assert_close(a["e"][-1], b["syn_e"])
        assert not a["e"][:-1].any()
    link_weights = a["level" if levels else "w"][-1]
    torch.testing.assert_close(link_weights, b["syn_level" if levels else "w"])
    assert link_weights[1] > (1 if levels else 0.25)


@pytest.mark.parametrize("slots", [0, 2])
def test_rigl_sprouts_from_a_feature_with_the_index_of_a_dormant_retina_channel(slots):
    cfg = _projected(lifetime_rigl=True, synapse_slots=slots, synapse_levels=4 if slots else 0, candidates=1)
    brain = GrowingBrain(cfg)
    key = randomness.key(17)
    g = brain.init(key, None, None)
    g["conn_mask"].zero_()
    g["conn_mask"][-1, 0] = 1
    g["w0"][-1, 0] = 0.5
    g["input_w"].zero_()
    g["input_w"][:, 2] = 1
    g["log_noise"].fill_(-torch.inf)
    g["log_theta_grow"].fill_(-10.0)
    obs = BrainObs.zeros(cfg).replace(scalar=torch.ones(1), reward_delta=torch.tensor(8.0))
    _, carry = brain.apply(g, brain.initialize_carry(key, None), obs)
    if slots:
        carry["cand_src"].fill_(1)
        carry["cand_dst"].fill_(brain.m - 1)
    _, grown = brain.apply(g, carry, obs)
    if slots:
        assert grown["syn_on"].all()
        assert grown["syn_dst"].tolist() == [3, 3]
        assert grown["syn_src"].tolist() == [0, 1]
    else:
        assert grown["conn_mask"][-1].all()
        assert not grown["conn_mask"][:-1].any()


def test_layer_reservation_and_expansion_preserve_different_inherited_depths():
    cfg = _projected()
    g = GrowingBrain(cfg).init(randomness.key(1), None, None)
    shallow = add_residual_layers(g, 2, reserve=True)
    deep = add_residual_layers(g, 2)
    batch = tree_stack([shallow, deep])
    reserved = add_residual_layers(batch, 3, reserve=True)
    torch.testing.assert_close(reserved["layer_count"], torch.tensor([1, 2]))
    torch.testing.assert_close(active_layers(reserved), torch.tensor([[True, False, False], [True, True, False]]))
    grown = add_residual_layers(batch, 3)
    torch.testing.assert_close(grown["layer_count"], torch.tensor([2, 3]))
    torch.testing.assert_close(active_layers(grown), torch.tensor([[True, True, False], [True, True, True]]))
    torch.testing.assert_close(grown["layer_w"][:, 0], g["layer_w"].expand(2, 2, 2))
    torch.testing.assert_close(grown["layer_w"][:, 1:], torch.eye(2).repeat(2, 2, 1, 1))
    assert not grown["layer_gate"][:, 1:].any()
    assert config_for_genome(BrainConfig(n_outputs=1), grown) == replace(
        BrainConfig(n_outputs=1), hidden_max=3, residual_layers=3, projection_width=2
    )


def test_legacy_layers_infer_their_full_depth_before_reserving_space():
    cfg = replace(_projected(), projection_width=0, residual_layers=2)
    g = GrowingBrain(cfg).init(randomness.key(1), None, None)
    del g["layer_count"]
    assert active_layers(g).all()
    reserved = add_residual_layers(g, 3, reserve=True)
    torch.testing.assert_close(reserved["layer_count"], torch.tensor(2))
    torch.testing.assert_close(active_layers(reserved), torch.tensor([True, True, False]))
    assert config_for_genome(_projected(), reserved) == replace(cfg, residual_layers=3)
