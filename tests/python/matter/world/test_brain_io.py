"""Check that every architecture receives the same sensors and drives the same motors (ADR 0033)."""

from dataclasses import fields

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import (
    ARCHITECTURES,
    BrainAction,
    BrainConfig,
    BrainObs,
    matter_brain_config,
)
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.matter.agents import BodyConfig, apply_actions
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.scripted import RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig, act_step, init_world
from evolutionary_neural_networks.matter.world.brain_io import (
    brain_actions,
    brain_step,
    observations,
)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("channels,scalars,outputs", [(0, 16, 13), (2, 20, 14)])
def test_every_architecture_keeps_its_action_and_memory(architecture, channels, scalars, outputs):
    body = BodyConfig(signal_channels=channels)
    config = matter_brain_config(architecture=architecture, scalar_inputs=scalars, n_outputs=outputs)
    brain = make_brain(config)

    def step(key):
        obs = BrainObs.zeros(config).replace(reward_delta=jnp.float32(3))
        carry = brain.initialize_carry(key, None)
        genome = brain.init(key, carry, obs)
        args = genome, carry, obs
        return brain_step(brain, body)(*args), brain.apply(*args)

    checked, direct = jax.jit(step)(jax.random.PRNGKey(4))
    assert checked[0].logits.shape == (outputs,)
    jax.tree.map(np.testing.assert_array_equal, checked, direct)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_x64_brain_can_repeat_steps_with_the_same_io(architecture):
    with jax.enable_x64(True):
        config = matter_brain_config(architecture=architecture)
        brain = make_brain(config)
        apply = brain_step(brain, BodyConfig())
        obs = BrainObs.zeros(config)

        def rollout(key):
            carry = brain.initialize_carry(key, None)
            genome = brain.init(key, carry, obs)

            def step(state, _):
                action, updated = apply(genome, state, obs)
                return updated, action.logits

            return jax.lax.scan(step, carry, None, length=2)

        _, logits = jax.eval_shape(rollout, jax.random.PRNGKey(4))
        assert logits.shape == (2, 13)
        assert logits.dtype == jnp.float32


class _Echo:
    def apply(self, params, carry, obs):
        return BrainAction(params), obs


def test_batched_brain_only_receives_its_senses_and_feedback():
    assert [f.name for f in fields(BrainObs)] == ["spatial", "scalar", "aim_features", "reward_delta", "born"]
    assert [f.name for f in fields(BrainAction)] == ["logits"]
    senses = tuple(
        jnp.arange(3 * n, dtype=jnp.float32).reshape(3, *shape)
        for n, shape in ((540, (54, 10)), (16, (16,)), (10, (10,)))
    )
    obs = observations(senses, jnp.array([1.0, 2.0, 3.0], jnp.float32))
    carry = jax.tree.map(jnp.zeros_like, obs)
    params = jnp.ones((3, 13), jnp.float32)
    alive = jnp.array([True, True, False])
    can_act = jnp.array([True, False, True])
    logits, seen = brain_actions(_Echo(), BodyConfig(), params, carry, obs, alive, can_act)
    np.testing.assert_array_equal(logits[0], params[0])
    np.testing.assert_array_equal(logits[1:], 0)
    for actual, expected in zip((seen.spatial, seen.scalar, seen.aim_features), senses, strict=True):
        np.testing.assert_array_equal(actual[:2], expected[:2])
        np.testing.assert_array_equal(actual[2], 0)
    np.testing.assert_array_equal(seen.reward_delta, [1, 2, 0])
    np.testing.assert_array_equal(seen.born, False)


@pytest.mark.parametrize("width", [13, 15])
def test_wrong_width_is_rejected_before_motor_resolution(width):
    body = BodyConfig(signal_channels=2)
    obs = BrainObs.zeros(BrainConfig(scalar_inputs=20, n_outputs=14))
    with pytest.raises(ValueError, match="logits"):
        jax.eval_shape(brain_step(_Echo(), body), jnp.zeros(width), None, obs)


@pytest.mark.parametrize(
    "shape,dtype", [((1, 13), jnp.float32), ((1, 15), jnp.float32), ((2, 14), jnp.float32), ((1, 14), jnp.int32)]
)
def test_motor_entry_points_reject_invalid_batches(chem, shape, dtype):
    body = BodyConfig(signal_channels=2)
    cfg = WorldConfig(Config(4, 4, 4), body=body, max_agents=1)
    state = init_world(cfg, chem, RandomAgent(), jax.random.PRNGKey(0))
    logits = jnp.zeros(shape, dtype)
    for resolve in (apply_actions, act_step):
        with pytest.raises(ValueError, match="expected logits"):
            resolve(state.cells, state.bodies, logits, chem, body, state.key)


def test_incompatible_inputs_fail_before_the_brain_runs():
    with pytest.raises(ValueError, match="spatial"):
        brain_step(make_brain(matter_brain_config(spatial_cells=55)), BodyConfig())
    with pytest.raises(ValueError, match="scalar inputs"):
        brain_step(make_brain(matter_brain_config()), BodyConfig(signal_channels=1))
    apply = brain_step(_Echo(), BodyConfig())
    obs = BrainObs.zeros(BrainConfig())
    with pytest.raises(ValueError, match="aim_features"):
        apply(jnp.zeros(13), None, obs.replace(aim_features=jnp.zeros(11)))
    with pytest.raises(ValueError, match="scalar"):
        apply(jnp.zeros(13), None, obs.replace(scalar=obs.scalar.astype(jnp.int32)))
    with pytest.raises(ValueError, match="logits"):
        apply(jnp.zeros(13, jnp.int32), None, obs)
