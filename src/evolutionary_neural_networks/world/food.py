"""A JaxLife map where food appears at random cells and slowly goes away if agents do not eat it.

Food is the terrain's `energy_amt`. All costs are flat and nothing drifts (no weather, no regrowth):
each step, every cell first loses `FOOD_DECAY` of its food, then `FOOD_SPAWN_PER_STEP` random cells each
get `FOOD_AMOUNT` more energy, up to `FOOD_MAX_PER_CELL`. JaxLife's own eat action (`EAT_RATE` x cell energy
per step) removes it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from world.structs import TerrainState  # JaxLife

from evolutionary_neural_networks.world.config import FOOD_DEFAULTS


class RandomFood:
    """Same interface as JaxLife's maps: initialize(rng) and update(world_state, rng) return 3 TerrainStates."""

    def __init__(self, config: dict):
        self.config = {**FOOD_DEFAULTS, **config}
        self.size = self.config["MAP_SIZE"]
        # Configs saved before FOOD_DECAY existed had no decay; keep that when such a snapshot is loaded.
        self.decay = float(config.get("FOOD_DECAY", 0.0))

    def _spawn(self, energy: jnp.ndarray, rng, count: int) -> jnp.ndarray:
        if count <= 0:
            return energy
        rx, ry = jax.random.split(rng)
        xs = jax.random.randint(rx, (count,), 0, self.size)
        ys = jax.random.randint(ry, (count,), 0, self.size)
        energy = energy.at[xs, ys].add(self.config["FOOD_AMOUNT"])
        return jnp.minimum(energy, self.config["FOOD_MAX_PER_CELL"])

    def initialize(self, rng):
        shape = (self.size, self.size)
        ones = jnp.ones(shape, jnp.float32)
        energy = self._spawn(jnp.zeros(shape, jnp.float32), rng, self.config["FOOD_INITIAL_CELLS"])
        terrain = TerrainState(
            energy_amt=energy,
            move_cost=ones,
            push_cost=ones,
            energy_gain=jnp.zeros(shape, jnp.float32),
            message_cost=ones,
            reproduce_cost=ones,
            max_energy=ones * self.config["FOOD_MAX_PER_CELL"],
            bits=jnp.zeros(shape, jnp.float32),
        )
        # JaxLife keeps a base terrain and noise angles for its weather; this map has neither, so it reuses
        # the terrain for both to keep World's state structure unchanged.
        return terrain, terrain, terrain

    def update(self, world_state, rng):
        terrain = world_state.terrain
        energy = terrain.energy_amt * (1.0 - self.decay) if self.decay > 0 else terrain.energy_amt
        energy = self._spawn(energy, rng, self.config["FOOD_SPAWN_PER_STEP"])
        new_terrain = terrain.replace(energy_amt=energy)
        return new_terrain, world_state.base_terrain, world_state.noise_angles
