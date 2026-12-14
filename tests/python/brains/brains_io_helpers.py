"""Shared matter-brain configs and observations for the brain I/O tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config


def _matter_cfg(**overrides):
    cfg = {"GROW_HIDDEN_MAX": 8, "GROW_INIT_CONNS": 6, "GROW_HORMONES": 0}
    cfg.update(overrides)
    return matter_brain_config(**cfg)


def _obs(key_int: int, reward_delta: float = 4.0, born: bool = False) -> BrainObs:
    """A seeded matter observation built in numpy, then transferred to jax once per leaf.

    The seeded draws stay deterministic in `key_int`, so runs that must share
    senses across reward deltas still see identical spatial, scalar, and aim
    inputs; only the stream differs from the old eager jax draws.
    """
    rng = np.random.default_rng(key_int)
    spatial = (0.5 * rng.standard_normal((54, 10))).astype(np.float32)
    scalar = np.concatenate([(0.5 * rng.standard_normal((15,))).astype(np.float32), np.ones((1,), np.float32)])
    aim = (0.5 * rng.standard_normal((10,))).astype(np.float32)
    return BrainObs(
        spatial=jnp.asarray(spatial),
        scalar=jnp.asarray(scalar),
        aim_features=jnp.asarray(aim),
        reward_delta=jnp.asarray(np.float32(reward_delta)),
        born=jnp.asarray(np.bool_(born)),
    )


def _init_genome(brain, key_int: int, carry, obs):
    """Init a genome under one jit, so parameter creation compiles once instead of per eager op."""
    return jax.jit(lambda k, c, o: brain.init(k, c, o))(jax.random.PRNGKey(key_int), carry, obs)


def _run_steps(brain, genome, carry, obs, steps: int):
    """Run `steps` brain applies under one jit (`fori_loop`); return the final carry."""

    @jax.jit
    def run(carry_in):
        def step(_i, c):
            _a, c_next = brain.apply(genome, c, obs)
            return c_next

        return jax.lax.fori_loop(0, steps, step, carry_in)

    return run(carry)
