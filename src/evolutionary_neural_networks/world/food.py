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
row 0 holds x0, y0, x1, y1, ..., and cell [1, 0] is 1 once the centers are set. Row 2 holds per-episode hidden
rules when enabled: [2, 0] is the food/poison cue polarity (+1 or -1 for FOOD_CUES), [2, 1..3] hold the
movement-axis flip signs (sx, sy) and initialized flag for MOTOR_FLIP, and [2, 4..6] hold the encoded colours
(eg_A, eg_B) and initialized flag for FOOD_CUE_RANDOM. So the world state keeps its structure, and older
snapshots or configs without these keys act as before.

With `SEASONS` on, time splits into blocks of `SEASON_LENGTH` steps: even blocks are plenty (normal spawns and
decay), odd blocks are famine (no spawns, and terrain food decays by `SEASON_FAMINE_DECAY` a step). Carried food
is in the agent slot, not the terrain, so it never decays. With `FOOD_CONSERVATION_COUNTERS` on, base terrain
bits row 3 holds two running totals: [3, 0] is all food put on the map (the initial food plus every spawn, after
the per-cell cap) and [3, 1] is all food lost to decay and drying. With `MEMORY_CUE` on, world/setup.py stamps a
landmark patch near the start and a distractor landmark opposite it, and this update removes both completely at
step `MEMORY_CUE_STEPS` and puts a rich patch at the stored target sector at step
`MEMORY_CUE_STEPS + MEMORY_DELAY`. The sector and landmark cells live in base bits row 2, columns 7 to 13.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from world.structs import TerrainState  # JaxLife

from evolutionary_neural_networks.world.config import FOOD_DEFAULTS, WATER_MOVE_COST

CANDIDATES = 64  # random cells tried when a patch center needs a place far enough from the others
LAKE_DISCS = 4  # discs in one lake: one at the center, the others up to one radius away
CUE_TYPE_A = 1.0  # stored in terrain.energy_gain (clipped to [0, 2]); HebbianBrain maps Type A -> +food
CUE_TYPE_B = 2.0  # stored in terrain.energy_gain; HebbianBrain maps Type B -> -food
CUE_RAND_MIN_ABS = 0.25  # keep random cue colours away from 0 so colour * amount never hides food in Hebbian view
CUE_RAND_MIN_GAP = 0.5  # minimum |c_A - c_B| separation between the two random cue colours
CUE_RAND_CANDIDATES = 32  # candidate colour pairs tried per episode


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
        self.cues = bool(config.get("FOOD_CUES", False))
        self.cue_random = bool(config.get("FOOD_CUE_RANDOM", False))
        self.cue_flip_every = int(config.get("FOOD_CUE_FLIP_EVERY", 0))
        if self.cue_flip_every < 0:
            raise ValueError("FOOD_CUE_FLIP_EVERY must be 0 or more")
        self.motor_flip = bool(config.get("MOTOR_FLIP", False))
        self.motor_flip_every = int(config.get("MOTOR_FLIP_EVERY", 0))
        if self.motor_flip_every < 0:
            raise ValueError("MOTOR_FLIP_EVERY must be 0 or more")
        self.memory_cue = bool(config.get("MEMORY_CUE", False))
        self.memory_delay = int(config.get("MEMORY_DELAY", 30))
        self.memory_cue_steps = int(config.get("MEMORY_CUE_STEPS", 10))
        self.memory_cue_amount = float(config.get("MEMORY_CUE_AMOUNT", 8.0))
        self.memory_target_amount = float(config.get("MEMORY_TARGET_AMOUNT", 64.0))
        self.memory_distractor_poison = bool(config.get("MEMORY_DISTRACTOR_POISON", True))
        if self.memory_cue and self.memory_delay < 0:
            raise ValueError("MEMORY_DELAY must be 0 or more")
        if self.memory_cue and self.memory_cue_steps < 1:
            raise ValueError("MEMORY_CUE_STEPS must be at least 1")
        if self.memory_cue and self.memory_distractor_poison and not self.cues:
            raise ValueError("MEMORY_DISTRACTOR_POISON needs FOOD_CUES (the poison rule reads cue types)")
        self.seasons = bool(config.get("SEASONS", False))
        self.season_length = int(config.get("SEASON_LENGTH", 100))
        self.famine_decay = float(config.get("SEASON_FAMINE_DECAY", 0.05))
        if self.seasons and self.season_length < 1:
            raise ValueError("SEASON_LENGTH must be at least 1")
        if not 0.0 <= self.famine_decay <= 1.0:
            raise ValueError("SEASON_FAMINE_DECAY must be from 0 to 1")
        self.counters = bool(config.get("FOOD_CONSERVATION_COUNTERS", False))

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

    def _sample_cells(self, rng, count: int, centers: jnp.ndarray | None):
        if centers is None:
            rx, ry = jax.random.split(rng)
            return jax.random.randint(rx, (count,), 0, self.size), jax.random.randint(ry, (count,), 0, self.size)
        rk, ro = jax.random.split(rng)
        which = jax.random.randint(rk, (count,), 0, self.patches)
        offset = jnp.round(jax.random.normal(ro, (count, 2)) * self.radius).astype(jnp.int32)
        cells = (centers[which] + offset) % self.size
        return cells[:, 0], cells[:, 1]

    def _apply_cue_batch(self, energy: jnp.ndarray, cue_map: jnp.ndarray, xs, ys, cue_val: float):
        added = jnp.zeros_like(energy).at[xs, ys].add(self.config["FOOD_AMOUNT"])
        hit = added > 0
        base_e = jnp.where(cue_map == cue_val, energy, 0.0)
        energy = jnp.where(hit, jnp.minimum(base_e + added, self.config["FOOD_MAX_PER_CELL"]), energy)
        cue_map = jnp.where(hit, cue_val, cue_map)
        return energy, cue_map

    def _spawn_cued(
        self,
        energy: jnp.ndarray,
        cue_map: jnp.ndarray,
        rng,
        count: int,
        centers=None,
        cue_a: float | jnp.ndarray = CUE_TYPE_A,
        cue_b: float | jnp.ndarray = CUE_TYPE_B,
    ):
        """Spawns `count` items split evenly between Type A and Type B, symmetric in collision order."""
        if count <= 0:
            return energy, cue_map
        half = count // 2
        rem = count - 2 * half
        ra, rb, r_ord, r_rem = jax.random.split(rng, 4)
        a_first = jax.random.bernoulli(r_ord)
        if half > 0:
            xa, ya = self._sample_cells(ra, half, centers)
            xb, yb = self._sample_cells(rb, half, centers)
            e1, c1 = self._apply_cue_batch(*self._apply_cue_batch(energy, cue_map, xa, ya, cue_a), xb, yb, cue_b)
            e2, c2 = self._apply_cue_batch(*self._apply_cue_batch(energy, cue_map, xb, yb, cue_b), xa, ya, cue_a)
            energy, cue_map = jnp.where(a_first, e1, e2), jnp.where(a_first, c1, c2)
        if rem > 0:
            r_cell, r_type = jax.random.split(r_rem)
            xr, yr = self._sample_cells(r_cell, rem, centers)
            cue_val = jnp.where(jax.random.bernoulli(r_type), cue_a, cue_b)
            energy, cue_map = self._apply_cue_batch(energy, cue_map, xr, yr, cue_val)
        return energy, cue_map

    @staticmethod
    def _sample_cue_colours(rng) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Draws (c_A, c_B) uniformly in [-1, -0.25] U [0.25, 1] with |c_A - c_B| >= 0.5, encoded in [0.5, 1.5]."""
        ra, rb = jax.random.split(rng)
        span = 1.0 - CUE_RAND_MIN_ABS
        ua = jax.random.uniform(ra, (CUE_RAND_CANDIDATES,), minval=-span, maxval=span)
        ub = jax.random.uniform(rb, (CUE_RAND_CANDIDATES,), minval=-span, maxval=span)
        ca = jnp.where(ua >= 0.0, ua + CUE_RAND_MIN_ABS, ua - CUE_RAND_MIN_ABS)
        cb = jnp.where(ub >= 0.0, ub + CUE_RAND_MIN_ABS, ub - CUE_RAND_MIN_ABS)
        gap = jnp.abs(ca - cb)
        ok = gap >= CUE_RAND_MIN_GAP
        pick = jnp.where(ok.any(), jnp.argmax(ok), jnp.argmax(gap))
        return 1.0 + 0.5 * ca[pick], 1.0 + 0.5 * cb[pick]

    @staticmethod
    def _store_cue_polarity(base: TerrainState, polarity: jnp.ndarray) -> TerrainState:
        return base.replace(bits=base.bits.at[2, 0].set(polarity.astype(base.bits.dtype)))

    @staticmethod
    def _store_cue_colours(base: TerrainState, cue_a: jnp.ndarray, cue_b: jnp.ndarray) -> TerrainState:
        bits = base.bits.at[2, 4].set(cue_a.astype(base.bits.dtype)).at[2, 5].set(cue_b.astype(base.bits.dtype))
        return base.replace(bits=bits.at[2, 6].set(1.0))

    @staticmethod
    def _store_motor_flip(base: TerrainState, sx: jnp.ndarray, sy: jnp.ndarray) -> TerrainState:
        bits = base.bits.at[2, 1].set(sx.astype(base.bits.dtype)).at[2, 2].set(sy.astype(base.bits.dtype))
        return base.replace(bits=bits.at[2, 3].set(1.0))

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

        # A Python loop, not lax.fori_loop: unrolled, the K small steps fuse into the world step. As a loop, each
        # step was a separate GPU launch, and the arena with 8 patches ran about 3 times slower.
        for k in range(self.patches):
            new = self._far_cell(jax.random.fold_in(rng, k), centers, jnp.arange(self.patches) != k)
            centers = centers.at[k].set(jnp.where(jump[k], new, centers[k]))
        return centers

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
        rng, rng_cue = jax.random.split(rng) if self.cues else (rng, None)
        rng, rng_col = jax.random.split(rng) if (self.cues and self.cue_random) else (rng, None)
        rng, rng_flip = jax.random.split(rng) if self.motor_flip else (rng, None)
        cue_a, cue_b = (
            self._sample_cue_colours(rng_col) if (self.cues and self.cue_random) else (CUE_TYPE_A, CUE_TYPE_B)
        )
        cue_map = empty
        if self.patches:
            rng_c, rng_f = jax.random.split(rng)
            centers = self._random_centers(rng_c)
            if self.cues:
                energy, cue_map = self._spawn_cued(
                    empty, empty, rng_f, self.config["FOOD_INITIAL_CELLS"], centers, cue_a, cue_b
                )
            else:
                energy = self._spawn_in_patches(empty, rng_f, self.config["FOOD_INITIAL_CELLS"], centers)
        elif self.cues:
            energy, cue_map = self._spawn_cued(empty, empty, rng, self.config["FOOD_INITIAL_CELLS"], None, cue_a, cue_b)
        else:
            energy = self._spawn(empty, rng, self.config["FOOD_INITIAL_CELLS"])
        if self.lakes:
            water = self.water_map(rng_w)
            energy = jnp.where(water, 0.0, energy)
            cue_map = jnp.where(water, 0.0, cue_map)
            move_cost = jnp.where(water, WATER_MOVE_COST, 1.0)
        else:
            move_cost = ones
        if self.cues:
            cue_map = jnp.where(energy > 1e-3, cue_map, 0.0)
        terrain = TerrainState(
            energy_amt=energy,
            move_cost=move_cost,
            push_cost=ones,
            energy_gain=cue_map,
            message_cost=ones,
            reproduce_cost=ones,
            max_energy=ones * self.config["FOOD_MAX_PER_CELL"],
            bits=empty,
        )
        # JaxLife keeps a base terrain and noise angles for its weather; this map has no weather, so it reuses
        # the terrain for both to keep World's state structure unchanged. With patches, cues, or motor flips, the
        # base terrain's bits hold the centers and hidden episode rules.
        base = self._store(terrain, centers) if self.patches else terrain
        if self.cues:
            pol = jnp.where(jax.random.bernoulli(rng_cue), 1.0, -1.0)
            base = self._store_cue_polarity(base, pol)
            if self.cue_random:
                base = self._store_cue_colours(base, cue_a, cue_b)
        if self.motor_flip:
            rx, ry = jax.random.split(rng_flip)
            sx = jnp.where(jax.random.bernoulli(rx), 1.0, -1.0)
            sy = jnp.where(jax.random.bernoulli(ry), 1.0, -1.0)
            base = self._store_motor_flip(base, sx, sy)
        if self.counters:
            # Row 3 collects the conservation totals: [3, 0] spawned (initial food first), [3, 1] decayed.
            base = base.replace(bits=base.bits.at[3, 0].set(jnp.sum(energy)).at[3, 1].set(0.0))
        return terrain, base, terrain

    def _update_rules(self, base: TerrainState, t, rng) -> TerrainState:
        """Updates cue polarity, random colours, and motor-flip signs in `base.bits` row 2 (only when enabled)."""
        if self.cues:
            rng, rc = jax.random.split(rng)
            fresh = jnp.where(jax.random.bernoulli(rc), 1.0, -1.0)
            pol = jnp.where(base.bits[2, 0] == 0.0, fresh, base.bits[2, 0])
            if self.cue_flip_every > 0:
                pol = jnp.where(((t + 1) % self.cue_flip_every) == 0, -pol, pol)
            base = self._store_cue_polarity(base, pol)
            if self.cue_random:
                rng, rcol = jax.random.split(rng)
                fa, fb = self._sample_cue_colours(rcol)
                ca = jnp.where(base.bits[2, 6] > 0.0, base.bits[2, 4], fa)
                cb = jnp.where(base.bits[2, 6] > 0.0, base.bits[2, 5], fb)
                base = self._store_cue_colours(base, ca, cb)
        if self.motor_flip:
            rx, ry = jax.random.split(rng)
            fx = jnp.where(jax.random.bernoulli(rx), 1.0, -1.0)
            fy = jnp.where(jax.random.bernoulli(ry), 1.0, -1.0)
            sx = jnp.where(base.bits[2, 3] > 0, base.bits[2, 1], fx)
            sy = jnp.where(base.bits[2, 3] > 0, base.bits[2, 2], fy)
            if self.motor_flip_every > 0:
                flip = ((t + 1) % self.motor_flip_every) == 0
                sx = jnp.where(flip, -sx, sx)
                sy = jnp.where(flip, -sy, sy)
            base = self._store_motor_flip(base, sx, sy)
        return base

    def prepare(self, world_state, rng):
        """A loaded world state with this map's lakes and patch centers added if it has none (a snapshot from a
        world without them). Call it once before the first step; update() expects them. Not for use under jit.
        """
        terrain, base = world_state.terrain, world_state.base_terrain
        rng_w, rng_c = jax.random.split(rng)
        if self.lakes and not bool(jnp.any(self.water(terrain))):
            water = self.water_map(rng_w)
            terrain = terrain.replace(
                move_cost=jnp.where(water, WATER_MOVE_COST, jnp.minimum(terrain.move_cost, 1.0)),
                energy_amt=jnp.where(water, 0.0, terrain.energy_amt),
            )
        if self.patches and not float(base.bits[1, 0]) > 0:
            base = self._store(base, self._random_centers(rng_c))
        return world_state.replace(terrain=terrain, base_terrain=base)

    def _patch_mask(self, cx, cy, plus: bool) -> jnp.ndarray:
        """Cells of one patch at (cx, cy): a plus of 5 cells, or a 3x3 block when `plus` is False (the map wraps)."""
        idx = jnp.arange(self.size)
        dx = jnp.abs(idx - cx)
        dx = jnp.minimum(dx, self.size - dx)
        dy = jnp.abs(idx - cy)
        dy = jnp.minimum(dy, self.size - dy)
        if plus:
            return (dx[:, None] + dy[None, :]) <= 1
        return (dx[:, None] <= 1) & (dy[None, :] <= 1)

    def _memory_transition(self, energy: jnp.ndarray, cue_map: jnp.ndarray, base: TerrainState, t):
        """Removes the landmarks at the cue-step boundary and spawns the target patch after the silent delay.

        The update at step t builds the terrain of step t + 1, so the landmarks are present for the agent steps
        0..MEMORY_CUE_STEPS - 1 and gone from step MEMORY_CUE_STEPS on, and the target patch first appears at
        step MEMORY_CUE_STEPS + MEMORY_DELAY. Returns (energy, cue_map, spawned, removed) for the counters.
        """
        if not self.memory_cue:
            return energy, cue_map, 0.0, 0.0
        ready = base.bits[2, 11] > 0.0
        new_t = t + 1
        land_mask = self._patch_mask(base.bits[2, 9].astype(jnp.int32), base.bits[2, 10].astype(jnp.int32), plus=True)
        dist_mask = self._patch_mask(base.bits[2, 12].astype(jnp.int32), base.bits[2, 13].astype(jnp.int32), plus=True)
        target_mask = self._patch_mask(base.bits[2, 7].astype(jnp.int32), base.bits[2, 8].astype(jnp.int32), plus=False)
        gone_mask = land_mask | dist_mask
        remove_now = ready & (new_t == self.memory_cue_steps)
        removed = jnp.where(remove_now, jnp.sum(jnp.where(gone_mask, energy, 0.0)), 0.0)
        energy = jnp.where(remove_now & gone_mask, 0.0, energy)
        cue_map = jnp.where(remove_now & gone_mask, 0.0, cue_map)
        target_now = ready & (new_t == self.memory_cue_steps + self.memory_delay)
        capped = jnp.minimum(self.memory_target_amount, float(self.config["FOOD_MAX_PER_CELL"]))
        spawned = jnp.where(target_now, jnp.sum(jnp.where(target_mask, capped - energy, 0.0)), 0.0)
        energy = jnp.where(target_now & target_mask, capped, energy)
        if self.cues:
            cue_map = jnp.where(target_now & target_mask, CUE_TYPE_A, cue_map)
        return energy, cue_map, spawned, removed

    def update(self, world_state, rng):
        terrain, base = world_state.terrain, world_state.base_terrain
        t = getattr(world_state, "t", 0)
        famine = False
        decay_loss = 0.0
        if self.seasons:
            famine = ((t // self.season_length) % 2) == 1
            decay_now = jnp.where(famine, self.famine_decay, self.decay)
            energy = terrain.energy_amt * (1.0 - decay_now)
            decay_loss = jnp.sum(terrain.energy_amt - energy)
        elif self.decay > 0:
            energy = terrain.energy_amt * (1.0 - self.decay)
            decay_loss = jnp.sum(terrain.energy_amt - energy)
        else:
            energy = terrain.energy_amt
        cue_map = jnp.where(energy > 1e-3, terrain.energy_gain, 0.0) if self.cues else terrain.energy_gain
        if self.lakes:
            rng, rng_w = jax.random.split(rng)
            water = self.water(terrain)  # a loaded snapshot gets its lakes from prepare(), once
            terrain = terrain.replace(move_cost=jnp.where(water, WATER_MOVE_COST, jnp.minimum(terrain.move_cost, 1.0)))
        if self.cues or self.motor_flip:
            rng, rng_rule = jax.random.split(rng)
            base = self._update_rules(base, t, rng_rule)
        cue_a, cue_b = (
            (base.bits[2, 4], base.bits[2, 5]) if (self.cues and self.cue_random) else (CUE_TYPE_A, CUE_TYPE_B)
        )
        spawned = 0.0
        dry_loss = 0.0
        if not self.patches:
            if self.cues:
                before, cue_before = energy, cue_map
                energy, cue_map = self._spawn_cued(
                    energy, cue_map, rng, self.config["FOOD_SPAWN_PER_STEP"], None, cue_a, cue_b
                )
                if self.counters:
                    spawned = jnp.sum(energy - before)
                if self.seasons:
                    spawned = jnp.where(famine, 0.0, spawned)
                    energy, cue_map = jnp.where(famine, before, energy), jnp.where(famine, cue_before, cue_map)
                dried = self._dry(energy, terrain)
                if self.counters:
                    dry_loss = jnp.sum(energy - dried)
                energy = dried
                cue_map = jnp.where(energy > 1e-3, cue_map, 0.0)
            else:
                before = energy
                energy = self._spawn(energy, rng, self.config["FOOD_SPAWN_PER_STEP"])
                if self.counters:
                    spawned = jnp.sum(energy - before)
                if self.seasons:
                    spawned = jnp.where(famine, 0.0, spawned)
                    energy = jnp.where(famine, before, energy)
                dried = self._dry(energy, terrain)
                if self.counters:
                    dry_loss = jnp.sum(energy - dried)
                energy = dried
        else:
            rng_new, rng_jump, rng_where, rng_food = jax.random.split(rng, 4)
            centers = self.centers(base)  # a loaded snapshot gets its centers from prepare(), once
            if self.move_every > 0:
                jump = jax.random.uniform(rng_jump, (self.patches,)) < 1.0 / self.move_every
                centers = self._move(rng_where, centers, jump)
            before, cue_before = energy, cue_map
            if self.cues:
                energy, cue_map = self._spawn_cued(
                    energy, cue_map, rng_food, self.config["FOOD_SPAWN_PER_STEP"], centers, cue_a, cue_b
                )
            else:
                energy = self._spawn_in_patches(energy, rng_food, self.config["FOOD_SPAWN_PER_STEP"], centers)
            if self.counters:
                spawned = jnp.sum(energy - before)
            if self.seasons:
                spawned = jnp.where(famine, 0.0, spawned)
                energy = jnp.where(famine, before, energy)
                cue_map = jnp.where(famine, cue_before, cue_map)
            dried = self._dry(energy, terrain)
            if self.counters:
                dry_loss = jnp.sum(energy - dried)
            energy = dried
            if self.cues:
                cue_map = jnp.where(energy > 1e-3, cue_map, 0.0)
            base = self._store(base, centers)
        energy, cue_map, mem_spawned, mem_removed = self._memory_transition(energy, cue_map, base, t)
        if self.counters:
            spawned = spawned + mem_spawned
            decayed = decay_loss + dry_loss + mem_removed
            base = base.replace(bits=base.bits.at[3, 0].add(spawned).at[3, 1].add(decayed))
        return terrain.replace(energy_amt=energy, energy_gain=cue_map), base, world_state.noise_angles

    def _dry(self, energy: jnp.ndarray, terrain: TerrainState) -> jnp.ndarray:
        """No food on water."""
        return jnp.where(self.water(terrain), 0.0, energy) if self.lakes else energy
