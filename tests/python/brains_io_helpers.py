"""Shared matter-brain configs, observations, and golden data for the brain I/O tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config

# Captured on clean main (706bb20) BEFORE the step 7a edits: legacy GrowingBrain, fixed
# seed/config, 5 steps through apply with the fixed obs sequence in `_golden_obs`.
# Action columns: x_move, y_move, push, eat, hit, reproduce.
GOLDEN_ACTIONS = [
    [-0.2563115060329437, 0.4021003544330597, 0.0, 0.0, 0.0, 1.0],
    [-0.23348192870616913, 0.014747481793165207, 0.0, 0.0, 0.0, 0.0],
    [-0.19493789970874786, 0.0525183342397213, 0.0, 0.0, 0.0, 0.0],
    [-0.28376874327659607, -0.1525520533323288, 0.0, 0.0, 0.0, 0.0],
    [0.0009739747038111091, -0.1967347264289856, 0.0, 1.0, 0.0, 1.0],
]
GOLDEN_LAST_ENERGY = 13.999900817871094
GOLDEN_LAST_COST = 0.26570165157318115
GOLDEN_W_SUM = -0.38124603033065796
GOLDEN_E_SUM = -5.552391529083252
GOLDEN_STATE_SUM = -0.07091064006090164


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


def _golden_obs(cfg, t: int):
    from world.structs import AgentObservation  # JaxLife

    base = AgentObservation.dummy_obs(cfg)
    key = jax.random.PRNGKey(123 + t)
    k_grid, _k_self = jax.random.split(key)
    grid = 0.1 * jax.random.normal(k_grid, base.grid.shape, dtype=jnp.float32)
    self_vec = base.self.at[0].set(jnp.log(10.0 + t))
    self_vec = self_vec.at[1].set(jnp.log(1.0 + t))
    self_vec = self_vec.at[-1].set(1.0)
    return AgentObservation(grid, base.agents, base.bots, self_vec)
