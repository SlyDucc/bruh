"""Contract tests for the opt-in Optic-Tectum WTA salience attention bottleneck in `GrowingBrain`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.growing.attention import update_salience_attention
from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import crossover_growing, growing_mutator


def _zero_obs(n_spatial=54, c_cell=10, n_scalar=16, reward=0.0):
    return BrainObs(
        spatial=jnp.zeros((n_spatial, c_cell), jnp.float32),
        scalar=jnp.zeros((n_scalar,), jnp.float32),
        aim_features=jnp.zeros((c_cell,), jnp.float32),
        reward_delta=jnp.asarray(reward, jnp.float32),
        born=jnp.zeros((), jnp.bool_),
    )


def test_salience_config_validation_and_shapes() -> None:
    """Salience attention requires `retina=True` and 54 spatial cells, and compacts `n_in`."""
    with pytest.raises(ValueError, match="GROW_RETINA"):
        BrainConfig(retina=False, salience_far_heads=3)
    with pytest.raises(ValueError, match="GROW_RETINA_EVOLVE"):
        BrainConfig(retina=True, retina_evolve=True, salience_far_heads=3)
    with pytest.raises(ValueError, match="BRAIN_SPATIAL_CELLS"):
        BrainConfig(retina=True, spatial_cells=27, salience_far_heads=3)
    with pytest.raises(ValueError, match="BRAIN_SPATIAL_CHANNELS"):
        BrainConfig(retina=True, spatial_channels=7, salience_far_heads=3)

    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=3, salience_near_heads=2)
    brain = GrowingBrain(cfg)
    assert brain.salience is True
    assert brain.n_in == 3 * 8 + 2 * 8 + 4 + 16
    assert brain.ret_shape == (15, 4)

    key = jax.random.PRNGKey(0)
    carry = brain.initialize_carry(key, None)
    genome = brain.init(key, carry, _zero_obs())
    assert genome["ret_w0"].shape == (15, 4)
    assert genome["sal_q_far0"].shape == (4, 3)
    assert genome["sal_q_near0"].shape == (4, 2)
    assert carry["sal_q_far"].shape == (4, 3)


def test_empty_sky_rays_stay_silent_even_with_nonzero_retinal_bias() -> None:
    """Hit-gating keeps sky misses (`prox == 0`) strictly silent regardless of `sal_ret_b0`."""
    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=3, salience_near_heads=2)
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(1)
    carry = brain.initialize_carry(key, None)
    genome = brain.init(key, carry, _zero_obs())
    genome["sal_ret_b0"] = jnp.full((4,), 2.5, jnp.float32)

    out = update_salience_attention(brain, genome, carry, _zero_obs(), jnp.bool_(False), jnp.float32(0.0))
    far_block = np.asarray(out["x"][: 3 * 8]).reshape(3, 8)
    # Every far slot is a sky miss (prox == 0), so attended yaw, pitch, prox, mass, and features stay zero.
    np.testing.assert_allclose(far_block, 0.0, atol=1e-4)


def test_salience_tracks_left_vs_right_target_coordinate() -> None:
    """Moving a high-salience stimulus from the left ray to the right ray flips attended yaw sign."""
    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=1, salience_near_heads=0)
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(2)
    carry = brain.initialize_carry(key, None)
    genome = brain.init(key, carry, _zero_obs())
    # Align channel 0 with channel 0 of raw input and point head 0 along retinal channel 0.
    genome["ret_w0"] = jnp.zeros((15, 4), jnp.float32).at[0, 0].set(3.0)
    genome["sal_ret_b0"] = jnp.zeros((4,), jnp.float32)
    genome["sal_q_far0"] = jnp.asarray([[4.0], [0.0], [0.0], [0.0]], jnp.float32)
    genome["sal_b_far"] = jnp.asarray([0.0], jnp.float32)
    genome["sal_log_temp_far"] = jnp.asarray([np.log(4.0)], jnp.float32)

    def make_scene(target_ray_idx: int):
        sp = np.zeros((54, 10), dtype=np.float32)
        # Background hits across all 27 far rays (prox=0.2, ch0=0.0)
        sp[27:, 7] = 0.2
        # Distinct target on one ray (ch0=1.0)
        sp[27 + target_ray_idx, 0] = 1.0
        return BrainObs(
            spatial=jnp.asarray(sp),
            scalar=jnp.zeros((16,), jnp.float32),
            aim_features=jnp.zeros((10,), jnp.float32),
            reward_delta=jnp.float32(0.0),
            born=jnp.bool_(False),
        )

    # Row 1 (level): col 0 is far-left (idx 9), col 8 is far-right (idx 17).
    left_out = update_salience_attention(brain, genome, carry, make_scene(9), jnp.bool_(False), jnp.float32(0.0))
    right_out = update_salience_attention(brain, genome, carry, make_scene(17), jnp.bool_(False), jnp.float32(0.0))
    left_yaw, right_yaw = float(left_out["x"][0]), float(right_out["x"][0])
    assert left_yaw < -0.5
    assert right_yaw > 0.5
    assert left_yaw == pytest.approx(-right_yaw, abs=1e-4)


def test_salience_plasticity_and_learning_off_and_mutator() -> None:
    """Far salience queries update under `M(t) != 0`, freeze under `learning_off`, and mutate cleanly."""
    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=3, salience_near_heads=2)
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(3)
    carry0 = brain.initialize_carry(key, None)
    genome = brain.init(key, carry0, _zero_obs())
    genome["ret_a"] = jnp.float32(0.8)
    genome["ret_b"] = jnp.float32(0.8)

    obs_aim = BrainObs(
        spatial=jnp.ones((54, 10), jnp.float32) * 0.3,
        scalar=jnp.zeros((16,), jnp.float32),
        aim_features=jnp.ones((10,), jnp.float32) * 0.7,
        reward_delta=jnp.float32(0.0),
        born=jnp.bool_(False),
    )
    obs_reward = obs_aim.replace(reward_delta=jnp.float32(40.0))

    # Step 0 sets trace; step 1 applies M(t) > 0 plasticity.
    _, carry1 = brain.apply(genome, carry0, obs_aim)
    _, carry2 = brain.apply(genome, carry1, obs_reward)
    assert not np.allclose(np.asarray(carry2["sal_q_far"]), np.asarray(genome["sal_q_far0"]))

    # Under learning_off, sal_q_far stays frozen at sal_q_far0.
    frozen = learning_off(genome)
    _, fc1 = brain.apply(frozen, carry0, obs_aim)
    _, fc2 = brain.apply(frozen, fc1, obs_reward)
    np.testing.assert_allclose(np.asarray(fc2["sal_q_far"]), np.asarray(frozen["sal_q_far0"]), atol=1e-6)

    # Mutator mutates sal_* genes cleanly without shape drift.
    mutate = growing_mutator(cfg)
    child = mutate(jax.random.PRNGKey(7), genome, 0.05)
    assert child["sal_q_far0"].shape == genome["sal_q_far0"].shape
    assert not np.allclose(np.asarray(child["sal_q_far0"]), np.asarray(genome["sal_q_far0"]))


def test_salience_patch_mode_attends_without_channel7_hit_flag() -> None:
    """With `salience_far_rays=False`, far 3x3x3 patch slots attend even when channel 7 (odor) is zero."""
    cfg = matter_brain_config(
        retina_out_channels=4,
        salience_far_heads=1,
        salience_near_heads=0,
        salience_far_rays=False,
    )
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(11)
    carry = brain.initialize_carry(key, None)
    genome = brain.init(key, carry, _zero_obs())
    genome["ret_w0"] = jnp.zeros((15, 4), jnp.float32).at[0, 0].set(3.0)
    genome["sal_ret_b0"] = jnp.zeros((4,), jnp.float32)
    genome["sal_q_far0"] = jnp.asarray([[4.0], [0.0], [0.0], [0.0]], jnp.float32)
    genome["sal_b_far"] = jnp.asarray([0.0], jnp.float32)
    genome["sal_log_temp_far"] = jnp.asarray([np.log(4.0)], jnp.float32)

    def make_patch_scene(far_idx: int):
        sp = np.zeros((54, 10), dtype=np.float32)
        # Channel 7 is odor = 0 everywhere; target sits at a single far 3x3x3 cell with ch0 = 1.0.
        sp[27 + far_idx, 0] = 1.0
        return BrainObs(
            spatial=jnp.asarray(sp),
            scalar=jnp.zeros((16,), jnp.float32),
            aim_features=jnp.zeros((10,), jnp.float32),
            reward_delta=jnp.float32(0.0),
            born=jnp.bool_(False),
        )

    # In _NEAR_COORDS, idx % 3 gives z in {-1, 0, +1}: idx 12 is (0, 1, -1) and idx 14 is (0, 1, +1).
    neg_out = update_salience_attention(brain, genome, carry, make_patch_scene(12), jnp.bool_(False), jnp.float32(0.0))
    pos_out = update_salience_attention(brain, genome, carry, make_patch_scene(14), jnp.bool_(False), jnp.float32(0.0))
    assert float(neg_out["x"][3]) > 0.5  # non-zero attention mass despite channel 7 == 0
    assert float(neg_out["x"][2]) < -0.5
    assert float(pos_out["x"][2]) > 0.5


def test_crossover_pairs_salience_genes_with_retina_parent() -> None:
    """`crossover_growing` keeps `ret_w0` and all `sal_*` leaves paired from the same parent."""
    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=3, salience_near_heads=2)
    brain = GrowingBrain(cfg)
    carry = brain.initialize_carry(jax.random.PRNGKey(0), None)
    p1 = brain.init(jax.random.PRNGKey(10), carry, _zero_obs())
    p2 = brain.init(jax.random.PRNGKey(20), carry, _zero_obs())
    # Force full structural overlap so crossover always recombines instead of falling back to p1.
    p2["conn_mask"] = p1["conn_mask"]
    for key_name in ("sal_ret_b0", "sal_b_far", "sal_log_temp_far", "sal_b_near", "sal_log_temp_near"):
        p2[key_name] = p1[key_name] + 1.0

    saw_p1 = False
    saw_p2 = False
    sal_keys = [k for k in p1 if k.startswith("sal_")]
    for seed in range(20):
        child = crossover_growing(jax.random.PRNGKey(seed), p1, p2)
        from_p2 = bool(np.allclose(np.asarray(child["ret_w0"]), np.asarray(p2["ret_w0"])))
        saw_p1 |= not from_p2
        saw_p2 |= from_p2
        ref = p2 if from_p2 else p1
        for k in sal_keys:
            np.testing.assert_allclose(np.asarray(child[k]), np.asarray(ref[k]))
    assert saw_p1 and saw_p2


def test_near_salience_masks_empty_air_and_self_while_tracking_matter_and_hazards() -> None:
    """Near attention ignores cool empty air, occluded zeros, and own-body slot 13, but tracks matter and fire."""
    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=0, salience_near_heads=1)
    brain = GrowingBrain(cfg)
    carry = brain.initialize_carry(jax.random.PRNGKey(21), None)
    genome = brain.init(jax.random.PRNGKey(22), carry, _zero_obs())
    genome["ret_w0"] = jnp.zeros((15, 4), jnp.float32).at[0, 0].set(3.0).at[5, 0].set(3.0).at[9, 0].set(3.0)
    genome["sal_ret_b0"] = jnp.full((4,), 1.5, jnp.float32)
    genome["sal_q_near0"] = jnp.asarray([[4.0], [0.0], [0.0], [0.0]], jnp.float32)
    genome["sal_b_near"] = jnp.asarray([1.0], jnp.float32)
    genome["sal_log_temp_near"] = jnp.asarray([np.log(4.0)], jnp.float32)

    def run(sp: np.ndarray) -> np.ndarray:
        obs = _zero_obs().replace(spatial=jnp.asarray(sp))
        return np.asarray(update_salience_attention(brain, genome, carry, obs, jnp.bool_(False), jnp.float32(0.0))["x"])

    # Cool empty air (state=1.0, temp=0.0) plus bright non-gas on own-body slot 13 stays silent.
    air_sp = np.zeros((54, 10), dtype=np.float32)
    air_sp[:27, :3] = [0.67, 0.78, 1.0]
    air_sp[:27, 3] = 1.0
    air_sp[13, :4] = [1.0, 1.0, 1.0, 0.0]
    assert float(run(air_sp)[3]) < 1e-4

    # Solid target on the right (slot 14: dr=+1) yields high mass and dr > 0.5.
    mat_sp = air_sp.copy()
    mat_sp[14, :5] = [1.0, 0.2, 0.2, 0.0, 0.5]
    mat_x = run(mat_sp)
    assert float(mat_x[3]) > 0.8 and float(mat_x[2]) > 0.5

    # Hot gas hazard (state=1.0, temp=0.9) on the left (slot 12: dr=-1) stays visible.
    fire_sp = air_sp.copy()
    fire_sp[12, 5] = 0.9
    fire_x = run(fire_sp)
    assert float(fire_x[3]) > 0.8 and float(fire_x[2]) < -0.5


def test_salience_decay_relaxes_toward_evolved_prior_not_zero() -> None:
    """Zero-reward steps preserve `ret_w0` and `sal_q_far0` instead of decaying eyesight toward zero."""
    cfg = matter_brain_config(retina_out_channels=4, salience_far_heads=3, salience_near_heads=2)
    brain = GrowingBrain(cfg)
    carry = brain.initialize_carry(jax.random.PRNGKey(31), None)
    genome = brain.init(jax.random.PRNGKey(32), carry, _zero_obs())
    genome["ret_log_decay"] = jnp.asarray(np.log(0.05), jnp.float32)

    obs = _zero_obs()
    for _ in range(100):
        _, carry = brain.apply(genome, carry, obs)
    np.testing.assert_allclose(np.asarray(carry["ret_w"]), np.asarray(genome["ret_w0"]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(carry["sal_q_far"]), np.asarray(genome["sal_q_far0"]), atol=1e-5)
