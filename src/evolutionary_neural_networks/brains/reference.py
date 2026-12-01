"""Hand-written reference brains with no parameters, for benchmarks and as viewer opponents.

- random: uniform random action outputs (the floor).
- still: all outputs zero, so it never moves or eats (shows the cost of living alone).
- greedy: walks to the nearest food cell it can see and always eats (a practical ceiling).

They have the same interface as JaxLife's Flax brains (initialize_carry, init, apply), so MixedBrain can hold them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from agent_brains.brain import logits_to_actions  # JaxLife

from evolutionary_neural_networks.brains.actions import action_logits_size

TERRAIN_FIELDS = 7  # TerrainState.to_obs: energy_amt, move_cost, push_cost, energy_gain, message, reproduce, max


class _NoParams:
    def __init__(self, config: dict):
        self.config = config

    def init(self, rng, carry, obs):
        return {}

    @staticmethod
    def initialize_carry(rng, input_shape):
        return jnp.zeros((1,), jnp.float32)


class StillBrain(_NoParams):
    def apply(self, params, carry, obs):
        return logits_to_actions(jnp.zeros(action_logits_size(self.config)), self.config), carry


class RandomBrain(_NoParams):
    """The carry is a PRNG key, split each step."""

    @staticmethod
    def initialize_carry(rng, input_shape):
        return rng

    def apply(self, params, carry, obs):
        key, sub = jax.random.split(carry)
        logits = jax.random.uniform(sub, (action_logits_size(self.config),), minval=-1.0, maxval=1.0)
        return logits_to_actions(logits, self.config), key


def food_grid(obs, config: dict) -> jnp.ndarray:
    """Food (terrain energy) in the agent's view as [dy, dx] around its cell, from the flattened grid observation.

    JaxLife builds the view with meshgrid (rows are y, columns are x) and then concatenates the 7 terrain
    fields per row, so row i of the flat grid is [energy x 9, move_cost x 9, ...].
    """
    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    return obs.grid.reshape(side, TERRAIN_FIELDS, side)[:, 0, :]


def water_grid(obs, config: dict) -> jnp.ndarray:
    """1 where the agent's view shows water (move_cost at least WATER_MOVE_COST), else 0, as [dy, dx]."""
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    move_cost = obs.grid.reshape(side, TERRAIN_FIELDS, side)[:, 1, :]
    return (move_cost >= WATER_MOVE_COST).astype(jnp.float32)


class GreedyBrain(_NoParams):
    def apply(self, params, carry, obs):
        r, cell = self.config["TERRAIN_VIEW_RANGE"], self.config["CELL_SIZE"]
        food = food_grid(obs, self.config)
        offsets = jnp.arange(-r, r + 1)
        dy, dx = jnp.meshgrid(offsets, offsets, indexing="ij")
        # Nearest food first (ties go to more food): travel costs energy, so far-away riches can starve it.
        score = jnp.where(food > 0.5, 100.0 - jnp.hypot(dx, dy) + 0.001 * food, -1.0)
        best = jnp.argmax(score)
        tx, ty = dx.reshape(-1)[best], dy.reshape(-1)[best]
        px, py = obs.self[2], obs.self[3]  # AgentState.to_obs: log energy, log age, pos_x, pos_y, ...
        has_food = score.reshape(-1)[best] > 0
        target_x = (jnp.floor(px / cell) + tx + 0.5) * cell
        target_y = (jnp.floor(py / cell) + ty + 0.5) * cell
        logits = jnp.zeros(action_logits_size(self.config))
        logits = logits.at[0].set(jnp.where(has_food, jnp.clip((target_x - px) / 2.0, -1.0, 1.0), 0.0))
        logits = logits.at[1].set(jnp.where(has_food, jnp.clip((target_y - py) / 2.0, -1.0, 1.0), 0.0))
        logits = logits.at[3].set(1.0)  # always eat; eating costs nothing in JaxLife
        return logits_to_actions(logits, self.config), carry
