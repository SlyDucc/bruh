"""Unit tests for evolvable multi-channel retina (`ret_mask` and per-channel plasticity)."""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator, mutate_growing


def _dummy_obs(cfg):
    return BrainObs(
        spatial=torch.ones((cfg.spatial_cells, cfg.spatial_channels), dtype=torch.float32) * 0.25,
        scalar=torch.zeros((cfg.scalar_inputs,), dtype=torch.float32),
        aim_features=torch.ones((cfg.spatial_channels,), dtype=torch.float32) * 0.5,
        reward_delta=torch.as_tensor(1.0, dtype=torch.float32),
        born=torch.as_tensor(False),
    )


def test_evolvable_retina_init_apply_and_mutations():
    cfg = matter_brain_config(retina_out_channels=6, retina_evolve=True, retina_init_channels=2, projection_width=0)
    brain = GrowingBrain(cfg)
    key = randomness.key(7)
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

    action, next_carry = brain.apply(params, carry, obs)
    assert action.logits.shape == (cfg.n_outputs,)
    assert np.all(np.isfinite(np.asarray(action.logits)))
    np.testing.assert_array_equal(np.asarray(next_carry["ret_w"][:, 2:]), 0.0)

    # Structural add mutation activates a third channel and immediately wires one synapse from it.
    grown = mutate_growing(
        randomness.key(1), params, 0.01, p_add_retina=1.0, p_del_retina=0.0, p_add_conn=0.0, p_del_conn=0.0
    )
    assert int(grown["ret_mask"].sum()) == 3
    grown_sp = np.asarray(grown["conn_mask"][:, : cfg.spatial_cells * 6]).reshape(-1, cfg.spatial_cells, 6)
    assert int(grown_sp[:, :, 2].sum()) == 1
    # Delete mutation does not wipe a wired channel; it only reaps unused (0-synapse) active channels.
    kept_wired = mutate_growing(
        randomness.key(2), grown, 0.01, p_add_retina=0.0, p_del_retina=1.0, p_add_conn=0.0, p_del_conn=0.0
    )
    assert int(kept_wired["ret_mask"].sum()) == 3
    unused_ch2 = {**grown, "conn_mask": grown["conn_mask"].clone()}
    unused_ch2["conn_mask"][:, 2 : cfg.spatial_cells * 6 : 6] = 0.0
    pruned = mutate_growing(
        randomness.key(2), unused_ch2, 0.01, p_add_retina=0.0, p_del_retina=1.0, p_add_conn=0.0, p_del_conn=0.0
    )
    assert int(pruned["ret_mask"].sum()) == 2
    assert float(pruned["ret_mask"][2]) == 0.0
    assert float(pruned["conn_mask"].sum()) >= 1.0

    mut = growing_mutator(cfg)
    pop = torch.vmap(lambda k: brain.init(k, carry, obs))(randomness.split(key, 8))
    pop2 = torch.vmap(lambda k, p: mut(k, p, 0.05))(randomness.split(randomness.key(99), 8), pop)
    assert pop2["ret_mask"].shape == (8, 6)
    assert np.all(np.asarray(pop2["ret_mask"].sum(axis=-1)) >= 1.0)


def test_legacy_retina_default_stays_scalar_without_mask():
    cfg = matter_brain_config()
    brain = GrowingBrain(cfg)
    key = randomness.key(0)
    params = brain.init(key, brain.initialize_carry(key, None), _dummy_obs(cfg))
    assert "ret_mask" not in params
    assert params["ret_log_eta"].shape == ()


def test_evolvable_retina_save_and_load_roundtrip(tmp_path):
    cfg = matter_brain_config(retina_out_channels=6, retina_evolve=True, retina_init_channels=2)
    brain = GrowingBrain(cfg)
    key = randomness.key(3)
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
    cfg = matter_brain_config(
        retina_out_channels=4, retina_evolve=True, retina_init_channels=2, lifetime_rigl=True, projection_width=0
    )
    brain = GrowingBrain(cfg)
    key = randomness.key(11)
    carry = brain.initialize_carry(key, None)
    obs = _dummy_obs(cfg)
    params = brain.init(key, carry, obs)
    # Inject a stray connection from inactive retinal channel 3; apply must mask it off.
    corrupt = {**params, "conn_mask": params["conn_mask"].clone()}
    corrupt["conn_mask"][brain.h_max, 3] = 1.0
    _, next_carry = brain.apply(corrupt, carry, obs)
    assert not bool(next_carry["conn_mask"][brain.h_max, 3])
