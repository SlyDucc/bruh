"""A small evolved MLP brain: the placeholder second brain type until the Hebbian brain exists."""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
from agent_brains.brain import logits_to_actions  # JaxLife

from evolutionary_neural_networks.brains.actions import action_logits_size


class MLPBrain(nn.Module):
    """Flattened observation -> tanh hidden layer -> action logits. No memory; the carry is unused."""

    config: dict
    hidden: int = 64

    @nn.compact
    def __call__(self, carry, obs):
        x = jnp.concatenate([obs.grid.reshape(-1), obs.agents.reshape(-1), obs.bots.reshape(-1), obs.self])
        h = jnp.tanh(nn.Dense(self.hidden)(x))
        logits = jnp.tanh(nn.Dense(action_logits_size(self.config))(h))
        return logits_to_actions(logits, self.config), carry

    @staticmethod
    def initialize_carry(rng, input_shape):
        return jnp.zeros((1,), jnp.float32)
