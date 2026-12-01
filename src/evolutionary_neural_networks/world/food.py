"""A JaxLife map where food appears at random cells, or in patches, and slowly goes away if agents do not eat it.

Food is the terrain's `energy_amt`. All costs are flat and nothing drifts (no weather, no regrowth):
each step, every cell first loses `FOOD_DECAY` of its food, then `FOOD_SPAWN_PER_STEP` cells each
get `FOOD_AMOUNT` more energy, up to `FOOD_MAX_PER_CELL`. JaxLife's own eat action (`EAT_RATE` x cell energy
per step) removes it.

With `FOOD_PATCHES` = 0 (the default), the cells are random. With K > 0, there are K patch centers, and each new
item lands near a random center: the offset in each axis is normal with `FOOD_PATCH_RADIUS` cells as the
standard deviation, and the map wraps. With `FOOD_PATCH_MOVE_EVERY` = T > 0, on each step each center jumps to a
new random cell with probability 1/T, so a patch stays T steps on average. Then an agent must find the new place,
and food left at the old place goes away with the decay.

The centers live in `base_terrain.bits` (JaxLife's weather maps use the base terrain; this map has no weather):
row 0 holds x0, y0, x1, y1, ..., and cell [1, 0] is 1 once the centers are set. So the world state keeps its
structure, and a snapshot from a world without patches gets centers on its first step with patches.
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
        self.patches = int(self.config["FOOD_PATCHES"])
        self.radius = float(self.config["FOOD_PATCH_RADIUS"])
        self.move_every = float(self.config["FOOD_PATCH_MOVE_EVERY"])
        if self.patches < 0 or 2 * self.patches > self.size:
            raise ValueError(f"FOOD_PATCHES must be from 0 to MAP_SIZE / 2 ({self.size // 2}), not {self.patches}")
        if self.patches and self.radius <= 0:
            raise ValueError("FOOD_PATCH_RADIUS must be more than 0")
        if self.move_every < 0:
            raise ValueError("FOOD_PATCH_MOVE_EVERY must be 0 (patches stay) or more")

    def _add(self, energy: jnp.ndarray, xs, ys) -> jnp.ndarray:
        energy = energy.at[xs, ys].add(self.config["FOOD_AMOUNT"])
        return jnp.minimum(energy, self.config["FOOD_MAX_PER_CELL"])

    def _spawn(self, energy: jnp.ndarray, rng, count: int) -> jnp.ndarray:
        if count <= 0:
            return energy
        rx, ry = jax.random.split(rng)
        xs = jax.random.randint(rx, (count,), 0, self.size)
        ys = jax.random.randint(ry, (count,), 0, self.size)
        return self._add(energy, xs, ys)

    def _spawn_in_patches(self, energy: jnp.ndarray, rng, count: int, centers: jnp.ndarray) -> jnp.ndarray:
        """`count` items, each near a random one of `centers` (shape (K, 2), cell coordinates)."""
        if count <= 0:
            return energy
        rk, ro = jax.random.split(rng)
        which = jax.random.randint(rk, (count,), 0, self.patches)
        offset = jnp.round(jax.random.normal(ro, (count, 2)) * self.radius).astype(jnp.int32)
        cells = (centers[which] + offset) % self.size
        return self._add(energy, cells[:, 0], cells[:, 1])

    def _random_centers(self, rng) -> jnp.ndarray:
        return jax.random.randint(rng, (self.patches, 2), 0, self.size)

    def centers(self, base: TerrainState) -> jnp.ndarray:
        """The patch centers stored in a base terrain, shape (K, 2)."""
        return base.bits[0, : 2 * self.patches].astype(jnp.int32).reshape(self.patches, 2)

    def _store(self, base: TerrainState, centers: jnp.ndarray) -> TerrainState:
        row = base.bits[0].at[: 2 * self.patches].set(centers.reshape(-1).astype(base.bits.dtype))
        return base.replace(bits=base.bits.at[0].set(row).at[1, 0].set(1.0))

    def initialize(self, rng):
        shape = (self.size, self.size)
        ones = jnp.ones(shape, jnp.float32)
        empty = jnp.zeros(shape, jnp.float32)
        if self.patches:
            rng_c, rng_f = jax.random.split(rng)
            centers = self._random_centers(rng_c)
            energy = self._spawn_in_patches(empty, rng_f, self.config["FOOD_INITIAL_CELLS"], centers)
        else:
            energy = self._spawn(empty, rng, self.config["FOOD_INITIAL_CELLS"])
        terrain = TerrainState(
            energy_amt=energy,
            move_cost=ones,
            push_cost=ones,
            energy_gain=empty,
            message_cost=ones,
            reproduce_cost=ones,
            max_energy=ones * self.config["FOOD_MAX_PER_CELL"],
            bits=empty,
        )
        # JaxLife keeps a base terrain and noise angles for its weather; this map has no weather, so it reuses
        # the terrain for both to keep World's state structure unchanged. With patches, the base terrain's
        # bits hold the centers.
        base = self._store(terrain, centers) if self.patches else terrain
        return terrain, base, terrain

    def update(self, world_state, rng):
        terrain, base = world_state.terrain, world_state.base_terrain
        energy = terrain.energy_amt * (1.0 - self.decay) if self.decay > 0 else terrain.energy_amt
        if not self.patches:
            energy = self._spawn(energy, rng, self.config["FOOD_SPAWN_PER_STEP"])
            return terrain.replace(energy_amt=energy), base, world_state.noise_angles
        rng_new, rng_jump, rng_where, rng_food = jax.random.split(rng, 4)
        fresh = self._random_centers(rng_new)
        centers = jnp.where(base.bits[1, 0] > 0, self.centers(base), fresh)  # set on the first step if missing
        if self.move_every > 0:
            jump = jax.random.uniform(rng_jump, (self.patches, 1)) < 1.0 / self.move_every
            centers = jnp.where(jump, self._random_centers(rng_where), centers)
        energy = self._spawn_in_patches(energy, rng_food, self.config["FOOD_SPAWN_PER_STEP"], centers)
        return terrain.replace(energy_amt=energy), self._store(base, centers), world_state.noise_angles
