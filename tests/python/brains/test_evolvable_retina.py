"""Unit tests for evolvable multi-channel retina (`ret_mask` and per-channel plasticity)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator, mutate_growing


def _dummy_obs(cfg):
    return BrainObs(
        spatial=jnp.ones((cfg.spatial_cells, cfg.spatial_channels), jnp.float32) * 0.25,
        scalar=jnp.zeros((cfg.scalar_inputs,), jnp.float32),
        aim_features=jnp.ones((cfg.spatial_channels,), jnp.float32) * 0.5,
        reward_delta=jnp.asarray(1.0, jnp.float32),
        born=jnp.asarray(False),
    )


def test_evolvable_retina_init_apply_and_mutations():
    cfg = matter_brain_config(retina_out_channels=6, retina_evolve=True, retina_init_channels=2)
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(7)
    carry = brain.initialize_carry(key, None)
    obs = _dummy_obs(cfg)
    params = brain.init(key, carry, obs)

    assert params["ret_mask"].shape == (6,)
    assert int(params["ret_mask"].sum()) == 2
    assert params["ret_log_eta"].shape == (6,)
    assert params["ret_a"].shape == (6,)
    # Initial connections only attach to active retinal channels (0 and 1) or scalars.
    sp_conn = np.asarray(params["conn_mask"][:, : cfg.spatial_cells * 6]).reshape(-1, cfg.spatial_cells, 6)
    assert sp_conn[:, :, 2:].sum() == 0.0

    # Forward step works under jit and keeps masked retinal channels zeroed.
    action, next_carry = jax.jit(brain.apply)(params, carry, obs)
    assert action.logits.shape == (cfg.n_outputs,)
    assert np.all(np.isfinite(np.asarray(action.logits)))
    np.testing.assert_array_equal(np.asarray(next_carry["ret_w"][:, 2:]), 0.0)

    # Structural add mutation activates a third channel and immediately wires one synapse from it.
    grown = mutate_growing(
        jax.random.PRNGKey(1), params, 0.01, p_add_retina=1.0, p_del_retina=0.0, p_add_conn=0.0, p_del_conn=0.0
    )
    assert int(grown["ret_mask"].sum()) == 3
    grown_sp = np.asarray(grown["conn_mask"][:, : cfg.spatial_cells * 6]).reshape(-1, cfg.spatial_cells, 6)
    assert int(grown_sp[:, :, 2].sum()) == 1
    # Delete mutation does not wipe a wired channel; it only reaps unused (0-synapse) active channels.
    kept_wired = mutate_growing(
        jax.random.PRNGKey(2), grown, 0.01, p_add_retina=0.0, p_del_retina=1.0, p_add_conn=0.0, p_del_conn=0.0
    )
    assert int(kept_wired["ret_mask"].sum()) == 3
    unused_ch2 = {
        **grown,
        "conn_mask": grown["conn_mask"].at[:, 2 : cfg.spatial_cells * 6 : 6].set(0.0),
    }
    pruned = mutate_growing(
        jax.random.PRNGKey(2), unused_ch2, 0.01, p_add_retina=0.0, p_del_retina=1.0, p_add_conn=0.0, p_del_conn=0.0
    )
    assert int(pruned["ret_mask"].sum()) == 2
    assert float(pruned["ret_mask"][2]) == 0.0
    assert float(pruned["conn_mask"].sum()) >= 1.0

    # Default growing_mutator works cleanly under vmap + jit.
    mut = growing_mutator(cfg)
    pop = jax.vmap(lambda k: brain.init(k, carry, obs))(jax.random.split(key, 8))
    pop2 = jax.jit(jax.vmap(lambda k, p: mut(k, p, 0.05)))(jax.random.split(jax.random.PRNGKey(99), 8), pop)
    assert pop2["ret_mask"].shape == (8, 6)
    assert np.all(np.asarray(pop2["ret_mask"].sum(axis=-1)) >= 1.0)


def test_legacy_retina_default_stays_scalar_without_mask():
    cfg = matter_brain_config()
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(0)
    params = brain.init(key, brain.initialize_carry(key, None), _dummy_obs(cfg))
    assert "ret_mask" not in params
    assert params["ret_log_eta"].shape == ()


def test_evolvable_retina_save_and_load_roundtrip(tmp_path):
    cfg = matter_brain_config(retina_out_channels=6, retina_evolve=True, retina_init_channels=2)
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(3)
    carry = brain.initialize_carry(key, None)
    obs = _dummy_obs(cfg)
    params = brain.init(key, carry, obs)
    path = save_genome(tmp_path / "retina.npz", params, cfg)
    loaded, loaded_cfg, _ = load_genome(path)
    assert loaded_cfg == cfg
    np.testing.assert_array_equal(np.asarray(loaded["ret_mask"]), np.asarray(params["ret_mask"]))
    act_a, _ = brain.apply(params, carry, obs)
    act_b, _ = brain.apply(loaded, carry, obs)
    np.testing.assert_allclose(np.asarray(act_b.logits), np.asarray(act_a.logits))


def test_evolvable_retina_masks_dense_synapses_during_apply():
    cfg = matter_brain_config(retina_out_channels=4, retina_evolve=True, retina_init_channels=2, lifetime_rigl=True)
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(11)
    carry = brain.initialize_carry(key, None)
    obs = _dummy_obs(cfg)
    params = brain.init(key, carry, obs)
    # Inject a stray connection from inactive retinal channel 3; apply must mask it off.
    corrupt = {**params, "conn_mask": params["conn_mask"].at[brain.h_max, 3].set(1.0)}
    _, next_carry = brain.apply(corrupt, carry, obs)
    assert not bool(next_carry["conn_mask"][brain.h_max, 3])
