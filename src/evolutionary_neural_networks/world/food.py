"""A JaxLife map where food appears at random cells, or in patches, and slowly goes away if agents do not eat it.

Food is the terrain's `energy_amt`. All costs are flat and nothing drifts (no weather, no regrowth):
each step, every cell first loses `FOOD_DECAY` of its food, then `FOOD_SPAWN_PER_STEP` cells each
get `FOOD_AMOUNT` more energy, up to `FOOD_MAX_PER_CELL`. JaxLife's own eat action (`EAT_RATE` x cell energy
per step) removes it.

With `FOOD_PATCHES` = 0 (the default), the cells are random. With K > 0, there are K patch centers, and each new
item lands near a random center: the offset in each axis is normal with `FOOD_PATCH_RADIUS` cells as the
standard deviation, and the map wraps. With `FOOD_PATCH_MOVE_EVERY` = T > 0, on each step each center jumps to a
new random cell with probability 1/T, so a patch stays T steps on average. Then an agent must find the new place,
and food left at the old place goes away with the decay. With `FOOD_PATCH_MIN_DISTANCE` = D > 0, a center
never starts or lands closer than D cells to another center: it takes the first of CANDIDATES random cells
that is far enough (or, if none is, the one farthest from the others).

Configs saved before FOOD_PATCHES existed get no patches, and before FOOD_PATCH_MIN_DISTANCE, no minimum, so
older snapshots and the patch-v1 benchmark act as they did.

With `WATER_BODIES` = L > 0, the map has L lakes of mean radius `WATER_RADIUS` cells. Each lake is a few
overlapping discs, so its edge is uneven. A water cell has move_cost `WATER_MOVE_COST` (land has 1), so agents
see water in their view. Food never stays on water, and world/setup.py stops agents from moving onto it. A world
state with no water (an older snapshot) gets its lakes on the first step with water.

The centers live in `base_terrain.bits` (JaxLife's weather maps use the base terrain; this map has no weather):
row 0 holds x0, y0, x1, y1, ..., and cell [1, 0] is 1 once the centers are set. So the world state keeps its
structure, and a snapshot from a world without patches gets centers on its first step with patches.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from world.structs import TerrainState  # JaxLife

from evolutionary_neural_networks.world.config import FOOD_DEFAULTS, WATER_MOVE_COST

CANDIDATES = 64  # random cells tried when a patch center needs a place far enough from the others
LAKE_DISCS = 4  # discs in one lake: one at the center, the others up to one radius away


class RandomFood:
    """Same interface as JaxLife's maps: initialize(rng) and update(world_state, rng) return 3 TerrainStates."""

    def __init__(self, config: dict):
        self.config = {**FOOD_DEFAULTS, **config}
        self.size = self.config["MAP_SIZE"]
        # Configs saved before FOOD_DECAY existed had no decay; keep that when such a snapshot is loaded.
        self.decay = float(config.get("FOOD_DECAY", 0.0))
        self.patches = int(config.get("FOOD_PATCHES", 0))
        self.min_distance = float(config.get("FOOD_PATCH_MIN_DISTANCE", 0.0))
        self.radius = float(self.config["FOOD_PATCH_RADIUS"])
        self.move_every = float(self.config["FOOD_PATCH_MOVE_EVERY"])
        if self.patches < 0 or 2 * self.patches > self.size:
            raise ValueError(f"FOOD_PATCHES must be from 0 to MAP_SIZE / 2 ({self.size // 2}), not {self.patches}")
        if self.patches and self.radius <= 0:
            raise ValueError("FOOD_PATCH_RADIUS must be more than 0")
        if self.move_every < 0:
            raise ValueError("FOOD_PATCH_MOVE_EVERY must be 0 (patches stay) or more")
        if self.min_distance < 0:  # a map too small for the distance gets centers as far apart as it can
            raise ValueError("FOOD_PATCH_MIN_DISTANCE must be 0 or more")
        self.lakes = int(self.config["WATER_BODIES"])
        self.lake_radius = float(self.config["WATER_RADIUS"])
        if self.lakes < 0 or (self.lakes and self.lake_radius <= 0):
            raise ValueError("WATER_BODIES must be 0 or more, and WATER_RADIUS more than 0")

    def water_map(self, rng) -> jnp.ndarray:
        """A new (size, size) bool map with `lakes` lakes, each a union of LAKE_DISCS discs; the map wraps."""
        rc, ro, rr = jax.random.split(rng, 3)
        centers = jax.random.uniform(rc, (self.lakes, 1, 2), maxval=self.size)
        offsets = jax.random.uniform(ro, (self.lakes, LAKE_DISCS, 2), minval=-1.0, maxval=1.0) * self.lake_radius
        offsets = offsets.at[:, 0].set(0.0)
        radii = self.lake_radius * jax.random.uniform(rr, (self.lakes, LAKE_DISCS), minval=0.5, maxval=1.0)
        discs = (centers + offsets).reshape(-1, 2)
        cells = jnp.stack(jnp.meshgrid(jnp.arange(self.size), jnp.arange(self.size), indexing="ij"), -1) + 0.5
        d = jnp.abs(cells[:, :, None, :] - discs[None, None])
        d = jnp.minimum(d, self.size - d)
        return jnp.any(jnp.sqrt((d**2).sum(-1)) < radii.reshape(-1)[None, None], axis=-1)

    @staticmethod
    def water(terrain: TerrainState) -> jnp.ndarray:
        return terrain.move_cost >= WATER_MOVE_COST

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
        if self.min_distance <= 0:
            return jax.random.randint(rng, (self.patches, 2), 0, self.size)
        centers = jnp.zeros((self.patches, 2), jnp.int32)

        def place(k, centers):
            others = jnp.arange(self.patches) < k  # the centers placed so far
            return centers.at[k].set(self._far_cell(jax.random.fold_in(rng, k), centers, others))

        return jax.lax.fori_loop(0, self.patches, place, centers)

    def _far_cell(self, rng, centers: jnp.ndarray, others: jnp.ndarray) -> jnp.ndarray:
        """A random cell at least min_distance from each center where `others` is True (the map wraps)."""
        cells = jax.random.randint(rng, (CANDIDATES, 2), 0, self.size)
        d = jnp.abs(cells[:, None, :] - centers[None, :, :])
        d = jnp.minimum(d, self.size - d)
        dist = jnp.where(others[None, :], jnp.sqrt((d**2).sum(-1).astype(jnp.float32)), jnp.inf).min(axis=1)
        ok = dist >= self.min_distance
        return cells[jnp.where(ok.any(), jnp.argmax(ok), jnp.argmax(dist))]

    def _move(self, rng, centers: jnp.ndarray, jump: jnp.ndarray) -> jnp.ndarray:
        """Each center where `jump` is True goes to a new random cell (far enough from the other centers)."""
        if self.min_distance <= 0:
            return jnp.where(jump[:, None], self._random_centers(rng), centers)

        def move_one(k, centers):
            new = self._far_cell(jax.random.fold_in(rng, k), centers, jnp.arange(self.patches) != k)
            return centers.at[k].set(jnp.where(jump[k], new, centers[k]))

        return jax.lax.fori_loop(0, self.patches, move_one, centers)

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
        rng, rng_w = jax.random.split(rng) if self.lakes else (rng, None)
        if self.patches:
            rng_c, rng_f = jax.random.split(rng)
            centers = self._random_centers(rng_c)
            energy = self._spawn_in_patches(empty, rng_f, self.config["FOOD_INITIAL_CELLS"], centers)
        else:
            energy = self._spawn(empty, rng, self.config["FOOD_INITIAL_CELLS"])
        if self.lakes:
            water = self.water_map(rng_w)
            energy = jnp.where(water, 0.0, energy)
            move_cost = jnp.where(water, WATER_MOVE_COST, 1.0)
        else:
            move_cost = ones
        terrain = TerrainState(
            energy_amt=energy,
            move_cost=move_cost,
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
        if self.lakes:
            rng, rng_w = jax.random.split(rng)
            water = self.water(terrain)
            water = jnp.where(jnp.any(water), water, self.water_map(rng_w))  # lakes on the first step if missing
            terrain = terrain.replace(move_cost=jnp.where(water, WATER_MOVE_COST, jnp.minimum(terrain.move_cost, 1.0)))
        if not self.patches:
            energy = self._spawn(energy, rng, self.config["FOOD_SPAWN_PER_STEP"])
            return terrain.replace(energy_amt=self._dry(energy, terrain)), base, world_state.noise_angles
        rng_new, rng_jump, rng_where, rng_food = jax.random.split(rng, 4)
        fresh = self._random_centers(rng_new)
        centers = jnp.where(base.bits[1, 0] > 0, self.centers(base), fresh)  # set on the first step if missing
        if self.move_every > 0:
            jump = jax.random.uniform(rng_jump, (self.patches,)) < 1.0 / self.move_every
            centers = self._move(rng_where, centers, jump)
        energy = self._spawn_in_patches(energy, rng_food, self.config["FOOD_SPAWN_PER_STEP"], centers)
        return (
            terrain.replace(energy_amt=self._dry(energy, terrain)),
            self._store(base, centers),
            world_state.noise_angles,
        )

    def _dry(self, energy: jnp.ndarray, terrain: TerrainState) -> jnp.ndarray:
        """No food on water."""
        return jnp.where(self.water(terrain), 0.0, energy) if self.lakes else energy
