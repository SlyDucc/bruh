"""Stage 3 tool/terrain-use task family and verified chain rollout (ADR 0013).

Solo worlds on a rotated irrigation depth task. The basin side and berm offset vary per seed, so no blind route can be
memorized. Material names live only here. Fitness downstream is food plus survival only; the rollout also verifies the
causal chain dig -> flood -> plant -> sprout with traced terrace and berm masks, under one compile for all
orientations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.grid_ops import (
    cells_from_material,
    rot_point,
    rotate_grid,
    rotate_mask,
    validate_square_side,
)
from sim.cells import Cells, Config, initial_cells
from sim.chemistry import Chemistry

__all__ = ["build_stage3_cells", "make_stage3_rollout", "stage3_flags"]


def build_stage3_cells(
    grid: Config, chem: Chemistry, seed: int, side: int | None = None
) -> tuple[Cells, np.ndarray, dict]:
    """Build one rotated depth-task world with a solo spawn.

    Canonical layout has the basin west (`side = 0`): rock floor
    under basin and berm, two-deep water, rock walls and a rock cap
    over the one-high clay berm, dry soil terrace east with one seed
    and a shallow drain. The berm column jitters by one cell from `seed`. Returns
    `(cells, spawn_pos, meta)` with `y = 3` berm and terrace masks.
    """
    validate_square_side(grid, "stage3", 12, 6)
    rng = np.random.default_rng(int(seed))
    if side is None:
        side = int(rng.integers(0, 4))
    side = int(side)
    if side not in (0, 1, 2, 3):
        raise ValueError(f"side must be 0, 1, 2, or 3, not {side}")
    berm_x = 6 + int(rng.integers(-1, 2))
    zb0 = max(2, grid.size_z // 2 - 4)
    zb1 = min(grid.size_z - 3, grid.size_z // 2 + 3)
    base = initial_cells(grid, chem)
    material = np.array(base.material)
    material[1:-1, 1:3, 1:-1] = material_id(chem, "soil")
    rock = material_id(chem, "rock")
    material[1 : berm_x + 1, 1:3, zb0 - 1 : zb1 + 2] = rock
    material[2:berm_x, 3:5, zb0 : zb1 + 1] = material_id(chem, "water")
    material[1, 3:5, zb0 : zb1 + 1] = rock
    material[1 : berm_x + 1, 3:5, zb0 - 1] = rock
    material[1 : berm_x + 1, 3:5, zb1 + 1] = rock
    material[berm_x, 4, zb0 : zb1 + 1] = rock
    material[berm_x, 3, zb0 : zb1 + 1] = material_id(chem, "clay")
    spawn_x = grid.size_x // 2 + 2
    spawn_z = (zb0 + zb1) // 2
    cols = [
        (x, z) for x in range(berm_x + 2, grid.size_x - 2) for z in range(zb0, zb1 + 1) if (x, z) != (spawn_x, spawn_z)
    ]
    if not cols:
        raise ValueError("no terrace column left for the dry seed on this grid")
    seed_x, seed_z = cols[int(rng.permutation(len(cols))[0])]
    material[seed_x, 3, seed_z] = material_id(chem, "seed")
    drain_x, drain_z = berm_x + 2, grid.size_z // 2
    if (drain_x, drain_z) == (seed_x, seed_z):
        drain_x += 1
    material[drain_x, 2, drain_z] = material_id(chem, "air")
    berm_mask = np.zeros((grid.size_x, grid.size_z), dtype=bool)
    berm_mask[berm_x, zb0 : zb1 + 1] = True
    terrace_mask = np.zeros_like(berm_mask)
    terrace_mask[berm_x + 1 : grid.size_x - 1, 1 : grid.size_z - 1] = True
    berm_coords = np.asarray([[berm_x, 3, z] for z in range(zb0, zb1 + 1)], dtype=np.int32)
    material = rotate_grid(material, side)
    berm_mask = rotate_mask(berm_mask, side)
    terrace_mask = rotate_mask(terrace_mask, side)
    n = grid.size_x
    berm_coords = np.asarray(
        [[rx, y, rz] for x, y, z in berm_coords for rx, rz in [rot_point(int(x), int(z), side, n)]],
        dtype=np.int32,
    )
    spawn_rx, spawn_rz = rot_point(spawn_x, spawn_z, side, n)
    cells = cells_from_material(base, chem, material)
    spawn = np.asarray([[spawn_rx, 3, spawn_rz]], dtype=np.int32)
    meta = {"berm_mask": berm_mask, "terrace_mask": terrace_mask, "side": side, "berm": berm_coords}
    return cells, spawn, meta


def _flooded(before, after, chem, berm_mask, terrace_mask):
    """Check transfer across an open berm even when water moves several cells between samples.

    Liquid alone can disappear by evaporation and appear as rain.
    The combined count can change when vapor drifts over the berm. Check both.
    """
    water, vapor = material_id(chem, "water"), material_id(chem, "vapor")

    def crossed(start, end):
        change = jnp.sum(end, axis=1, dtype=jnp.int32) - jnp.sum(start, axis=1, dtype=jnp.int32)
        released = jnp.sum(jnp.where(terrace_mask, 0, change)) < 0
        received = jnp.sum(jnp.where(terrace_mask, change, 0)) > 0
        return released & received

    start, end = before.material == water, after.material == water
    liquid = crossed(start, end)
    total = crossed(start | (before.material == vapor), end | (after.material == vapor))
    row = after.material[:, 3, :]
    opened = jnp.any(berm_mask & ((row == water) | (row == material_id(chem, "air"))))
    arrived = jnp.any(terrace_mask & ~start[:, 3, :] & end[:, 3, :])
    return opened & liquid & total & arrived


def stage3_flags(before, after, chem, berm_mask, terrace_mask, events, progress):
    """Credit a berm dig, water transfer to the terrace, a later seed placement and its subsequent sprout.

    `before` and `after` are the `Cells` on both sides of one world step.

    Flooding can follow the dig in the same step, but placement needs water in the previous carry.
    Placement comes before physics, so the seed can already be a plant at the end of that step.

    Follow the placed seed when matter moves it, while it is the only loose seed in the world. Every new plant grows
    from a seed, so the plant that replaces it is its sprout. Forget a seed that goes without a new plant, or that
    a second loose seed joins. A loose seed never gets younger, so a lower age means that a new seed took its place in
    the same step (ADR 0031).
    """
    dug, wet, placed, sprouted, pending = progress
    dig, place, x, y, z, original, deposited = events
    seed = material_id(chem, "seed")
    plant = material_id(chem, "plant")
    earth = (original == material_id(chem, "clay")) | (original == material_id(chem, "soil"))
    dug = dug | jnp.any(dig & earth & (y == 3) & berm_mask[x, z])
    flooded = _flooded(before, after, chem, berm_mask, terrace_mask)
    planted = place & (deposited == seed)
    qualified = wet & jnp.any(planted & (y == 3) & terrace_mask[x, z])
    was_seed, is_seed = before.material == seed, after.material == seed
    sole_seed = jnp.sum(was_seed) + jnp.sum(planted) == 1
    tracked = (pending | qualified) & sole_seed
    left = jnp.sum(is_seed)
    grew = jnp.sum(after.material == plant) > jnp.sum(before.material == plant)
    same = jnp.max(after.age * is_seed) >= jnp.max(before.age * was_seed)
    sprouted = sprouted | (tracked & (left == 0) & grew)
    pending = tracked & (left == 1) & same
    return dug, wet | (dug & flooded), placed | qualified, sprouted, pending


def make_stage3_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return per-agent food and survival plus the six per-world irrigation flags."""

    def one_world(state, genomes, berm_mask, terrace_mask):
        def scan_body(carry, offset):
            cur, food, alive, progress = carry
            nxt, metrics = step_world(
                cur, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks, record_events=True
            )
            progress = stage3_flags(
                cur.cells,
                nxt.cells,
                chem,
                berm_mask,
                terrace_mask,
                metrics["action_events"],
                progress,
            )
            food = food + metrics["food_eaten"]
            alive = alive + metrics["alive"].astype(jnp.float32)
            return (nxt, food, alive, progress), None

        zero = jnp.zeros(state.bodies.alive.shape, jnp.float32)
        initial = (False,) * 5
        (_, food, alive, progress), _ = jax.lax.scan(
            scan_body, (state, zero, zero, initial), jnp.arange(int(steps), dtype=jnp.int32), unroll=1
        )
        dug, wet, placed, sprouted, _ = progress
        growth = wet & sprouted
        return food, alive, dug, wet, growth, placed, sprouted, dug & wet & placed & growth

    @jax.jit
    def run(states, genomes, berm_masks, terrace_masks):
        return jax.vmap(one_world)(states, genomes, berm_masks, terrace_masks)

    return run
