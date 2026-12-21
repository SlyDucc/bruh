"""Check floating-point sparse learning against the dense equations and scaled wiring edits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import _dummy_obs
from evolutionary_neural_networks.brains.growing import GrowingBrain, network_size
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator


@pytest.mark.parametrize("hormones", [0, 4])
def test_sparse_learning_matches_dense(hormones):
    config = matter_brain_config(hidden_max=4, hormones=hormones, stdp=True, cost_synapse=0.02)
    dense = GrowingBrain(config)
    sparse = GrowingBrain(config, float_slots=32)
    key = jax.random.PRNGKey(5)
    obs = _dummy_obs(config)
    obs = obs.replace(spatial=jnp.ones_like(obs.spatial), scalar=jnp.ones_like(obs.scalar))
    a = dense.initialize_carry(key, None)
    b = sparse.initialize_carry(key, None)
    genome = dense.init(key, a, obs)
    genome["node_mask"] = genome["node_mask"].at[0].set(1)
    genome["conn_mask"] = genome["conn_mask"].at[0, -1].set(1).at[-1, dense.n_in].set(1)
    genome["w0"] = genome["w0"].at[0, -1].set(0.3).at[-1, dense.n_in].set(-0.4)
    packed = sparse.prepare(genome)
    assert "w0" not in packed and "conn_mask" not in packed
    assert b["w"].shape == b["syn_e"].shape == (32,)
    syn = packed["syn"]
    ix = syn["dst"], syn["src"]
    assert int(syn["on"].sum()) == 18
    for reward in [0.0, 60.0, -25.0, 0.0]:
        obs = obs.replace(reward_delta=jnp.asarray(reward))
        action, a = dense.apply(genome, a, obs)
        other, b = sparse.apply(packed, b, obs)
        np.testing.assert_allclose(action.logits, other.logits, atol=1e-6)
        np.testing.assert_allclose(a["last_cost"], b["last_cost"])
        np.testing.assert_allclose(a["w"][ix] * syn["on"], b["w"], atol=1e-6)
        np.testing.assert_allclose(a["e"][ix] * syn["on"], b["syn_e"], atol=1e-6)
    with pytest.raises(ValueError, match="exceed"):
        GrowingBrain(config, float_slots=17).prepare(genome)


@pytest.mark.parametrize(("active", "added"), [(64, 1), (128, 2)])
def test_scaled_edits_follow_active_neurons(active, added):
    config = matter_brain_config(
        hidden_max=128, mut_add_conn=1.0, mut_del_conn=0.0, mut_add_neuron=0.0, mut_del_neuron=0.0
    )
    brain = GrowingBrain(config)
    key = jax.random.PRNGKey(1)
    g = brain.init(key, None, None)
    g["node_mask"] = g["node_mask"].at[:active].set(1)
    child = growing_mutator(config, scale_connections=True)(key, g, 0.0)
    assert int(network_size(child)[0]) == config.init_conns + added
    assert int(network_size(growing_mutator(config)(key, g, 0.0))[0]) == config.init_conns + 1


def test_sparse_drive_repeats_across_duplicate_agents():
    config = matter_brain_config(hidden_max=4, init_conns=119)
    brain = GrowingBrain(config, float_slots=128)
    key = jax.random.PRNGKey(56)
    g = brain.prepare(brain.init(key, None, None))
    obs = _dummy_obs(config)
    obs = obs.replace(spatial=jnp.ones_like(obs.spatial), scalar=jnp.ones_like(obs.scalar))

    def one(genome):
        def step(carry, t):
            action, carry = brain.apply(genome, carry, obs.replace(reward_delta=jnp.where(t % 2 == 0, -25.0, 60.0)))
            return carry, action.logits

        return jax.lax.scan(step, brain.initialize_carry(key, None), jnp.arange(32))[1]

    batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (16, *x.shape)), g)
    run = jax.jit(jax.vmap(one))
    logits = run(batch)
    assert np.isfinite(logits).all()
    np.testing.assert_array_equal(logits, jnp.broadcast_to(logits[0], logits.shape))
    np.testing.assert_array_equal(run(batch), logits)
