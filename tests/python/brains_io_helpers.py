"""Shared matter-brain configs and observations for the brain I/O tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config


def _matter_cfg(**overrides):
    cfg = {"GROW_HIDDEN_MAX": 8, "GROW_INIT_CONNS": 6, "GROW_HORMONES": 0}
    cfg.update(overrides)
    return matter_brain_config(**cfg)


def _obs(key_int: int, reward_delta: float = 4.0, born: bool = False) -> BrainObs:
    k_spatial, k_scalar, k_aim = jax.random.split(jax.random.PRNGKey(key_int), 3)
    scalar = jnp.concatenate(
        [
            0.5 * jax.random.normal(k_scalar, (15,), dtype=jnp.float32),
            jnp.ones((1,), jnp.float32),
        ]
    )
    return BrainObs(
        spatial=0.5 * jax.random.normal(k_spatial, (54, 10), dtype=jnp.float32),
        scalar=scalar,
        aim_features=0.5 * jax.random.normal(k_aim, (10,), dtype=jnp.float32),
        reward_delta=jnp.asarray(reward_delta, jnp.float32),
        born=jnp.asarray(born, jnp.bool_),
    )


def _run_steps(brain, genome, carry, obs, steps: int):
    action = None
    for _ in range(steps):
        action, carry = brain.apply(genome, carry, obs)
    return action, carry
