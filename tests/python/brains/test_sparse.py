"""Check floating-point sparse learning against the dense equations and scaled wiring edits."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import _dummy_obs
from evolutionary_neural_networks.brains.growing import GrowingBrain, network_size
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.tensors import tree_map


@pytest.mark.parametrize("hormones", [0, 4])
def test_sparse_learning_matches_dense(hormones):
    config = matter_brain_config(hidden_max=4, hormones=hormones, stdp=True)
    dense = GrowingBrain(config)
    sparse = GrowingBrain(config, float_slots=32)
    key = randomness.key(5)
    obs = _dummy_obs(config)
    obs = obs.replace(spatial=torch.ones_like(obs.spatial), scalar=torch.ones_like(obs.scalar))
    a = dense.initialize_carry(key, None)
    b = sparse.initialize_carry(key, None)
    genome = dense.init(key, a, obs)
    genome["node_mask"][0] = 1
    genome["conn_mask"][0, -1] = genome["conn_mask"][-1, dense.n_in] = 1
    genome["w0"][0, -1] = 0.3
    genome["w0"][-1, dense.n_in] = -0.4
    packed = sparse.prepare(genome)
    assert "w0" not in packed and "conn_mask" not in packed
    assert b["w"].shape == b["syn_e"].shape == (32,)
    syn = packed["syn"]
    ix = syn["dst"], syn["src"]
    assert int(syn["on"].sum()) == 18
    for reward in [0.0, 60.0, -25.0, 0.0]:
        obs = obs.replace(reward_delta=torch.as_tensor(reward))
        action, a = dense.apply(genome, a, obs)
        other, b = sparse.apply(packed, b, obs)
        np.testing.assert_allclose(action.logits, other.logits, atol=1e-6)
        np.testing.assert_allclose(a["w"][ix] * syn["on"], b["w"], atol=1e-6)
        np.testing.assert_allclose(a["e"][ix] * syn["on"], b["syn_e"], atol=1e-6)
    with pytest.raises(ValueError, match="exceed"):
        GrowingBrain(config, float_slots=17).prepare(genome)


def test_padded_list_keeps_first_link_and_dense_rounding_through_learning():
    config = matter_brain_config(hidden_max=4, hormones=4, stdp=True, init_conns=45)
    dense = GrowingBrain(config)
    sparse = GrowingBrain(config, float_slots=64)
    key = randomness.key(73)
    obs = _dummy_obs(config)
    obs = obs.replace(spatial=torch.ones_like(obs.spatial), scalar=torch.ones_like(obs.scalar))
    a, b = dense.initialize_carry(key, None), sparse.initialize_carry(key, None)
    genome = dense.init(key, a, obs)
    genome["node_mask"][0] = 1
    genome["conn_mask"][0, 0] = 1
    genome["w0"][0, 0] = 0.3
    packed = sparse.prepare(genome, dense_drive=True)
    syn = packed["syn"]
    assert packed["dense_index"][0] == 0
    assert packed["dense_index"].unique().numel() == sparse.slots
    assert (packed["dense_index"][~syn["on"]] >= dense.m * dense.n_nodes).all()
    ix = syn["dst"], syn["src"]
    for reward in [0.0, -0.85, 60.0, -25.0] * 4:
        obs = obs.replace(reward_delta=torch.as_tensor(reward))
        action, a = dense.apply(genome, a, obs)
        other, b = sparse.apply(packed, b, obs)
        assert torch.equal(action.logits, other.logits)
        assert torch.equal(a["state"], b["state"])
        assert torch.equal(a["w"][ix] * syn["on"], b["w"])
        assert torch.equal(a["e"][ix] * syn["on"], b["syn_e"])


@pytest.mark.parametrize(("active", "added"), [(64, 1), (128, 2)])
def test_scaled_edits_follow_active_neurons(active, added):
    config = matter_brain_config(
        hidden_max=128, mut_add_conn=1.0, mut_del_conn=0.0, mut_add_neuron=0.0, mut_del_neuron=0.0
    )
    brain = GrowingBrain(config)
    key = randomness.key(1)
    g = brain.init(key, None, None)
    g["node_mask"][:active] = 1
    child = growing_mutator(config, scale_connections=True)(key, g, 0.0)
    assert int(network_size(child)[0]) == config.init_conns + added
    assert int(network_size(growing_mutator(config)(key, g, 0.0))[0]) == config.init_conns + 1


def test_sparse_drive_repeats_across_duplicate_agents():
    config = matter_brain_config(hidden_max=4, init_conns=119)
    brain = GrowingBrain(config, float_slots=128)
    key = randomness.key(56)
    g = brain.prepare(brain.init(key, None, None))
    obs = _dummy_obs(config)
    obs = obs.replace(spatial=torch.ones_like(obs.spatial), scalar=torch.ones_like(obs.scalar))

    def one(genome):
        carry = brain.initialize_carry(key, None)
        logits = []
        for reward in torch.tensor([-25.0, 60.0] * 16):
            action, carry = brain.apply(genome, carry, obs.replace(reward_delta=reward))
            logits.append(action.logits)
        return torch.stack(logits)

    batch = tree_map(lambda x: torch.broadcast_to(x, (16, *x.shape)), g)
    run = torch.vmap(one)
    logits = run(batch)
    assert logits.isfinite().all()
    np.testing.assert_array_equal(logits, torch.broadcast_to(logits[0], logits.shape))
    np.testing.assert_array_equal(run(batch), logits)
