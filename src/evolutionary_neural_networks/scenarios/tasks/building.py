"""Water-retention dam building task family (ADR 0012 Slice 9b).

A solo physics-only building task: a walled western reservoir of
water drains through a two-cell breach in the eastern garden wall
into a deep pit unless the agent plugs it with carried bricks.
Plugging the breach backs water up over the dry soil garden beds,
which irrigates the seed planted there. There is no hand-coded
shelter bonus; `place` pays only through water retention and the
life pass. The layout rotates by `side` quarter turns so no blind
route can be memorized. Material names live only here.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.schema.base import SOLID
from evolutionary_neural_networks.matter.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.grid_ops import (
    cells_from_material,
    rot_point,
    rotate_grid,
    rotate_mask,
    validate_square_side,
)

__all__ = ["build_building_cells", "dam_standing", "make_building_rollout"]


def _layout(grid: Config, rng: np.random.Generator, n_bricks: int = 4) -> dict:
    """Return canonical (side 0) layout landmarks for a square grid."""
    n = grid.size_x
    zc = n // 2
    east = zc + 1
    zb = zc - 1 + int(rng.integers(-1, 2))
    beds: list[tuple[int, int]] = []
    for x in range(5, east):
        for z in list(range(zc - 5, zc - 2)) + list(range(zc + 2, zc + 5)):
            beds.append((x, z))
    for x in (east - 2, east - 1):
        for z in range(zc - 2, zc + 2):
            beds.append((x, z))
    bed_set = set(beds)
    spawn = (east - 1, zc)
    near = [
        (x, z) for (x, z) in sorted(bed_set) if east - 3 <= x <= east - 1 and zb - 2 <= z <= zb + 3 and (x, z) != spawn
    ]
    if len(near) < n_bricks:
        raise ValueError(f"garden too small to place {n_bricks} bricks near the breach")
    bricks = [near[int(i)] for i in rng.permutation(len(near))[:n_bricks]]
    dry = [
        (x, z)
        for (x, z) in sorted(bed_set)
        if x >= east - 2 and (zc - 5 <= z <= zc - 3 or zc + 2 <= z <= zc + 4) and (x, z) != spawn
    ]
    if not dry:
        raise ValueError("garden too small to place a dry seed away from the spill")
    seed_col = dry[int(rng.permutation(len(dry))[0])]
    return {
        "zc": zc,
        "east": east,
        "zb": zb,
        "res_z0": zc - 3,
        "res_z1": zc + 2,
        "beds": sorted(bed_set),
        "spawn": spawn,
        "bricks": bricks,
        "seed_col": seed_col,
    }


def _paint_canonical(material, chem: Chemistry, n: int, lay: dict, breach_width: int) -> None:
    """Paint the canonical (side 0) dam layout into `material` in place."""
    zc, east, zb = lay["zc"], lay["east"], lay["zb"]
    res_z0, res_z1 = lay["res_z0"], lay["res_z1"]
    soil = material_id(chem, "soil")
    rock = material_id(chem, "rock")
    air = material_id(chem, "air")
    material[1:-1, 1:3, 1:-1] = soil
    material[east + 1 : n - 1, 1:4, 2 : n - 2] = air
    material[1:7, 1:3, res_z0 - 1 : res_z1 + 2] = rock
    material[5:7, 1:3, zc - 2 : zc + 2] = rock
    for x, z in lay["beds"]:
        material[x, 1:3, z] = soil
    material[1, 3:5, res_z0 - 1 : res_z1 + 2] = rock
    material[1 : east + 1, 3:5, res_z0 - 1] = rock
    material[1 : east + 1, 3:5, res_z1 + 1] = rock
    material[1 : east + 1, 3:5, 2] = rock
    material[1 : east + 1, 3:5, n - 3] = rock
    material[east, 2:5, 2 : n - 2] = rock
    material[east, 3, zb : zb + breach_width] = air
    material[2:5, 3:5, res_z0 : res_z1 + 1] = material_id(chem, "water")
    for x, z in lay["bricks"]:
        material[x, 3, z] = material_id(chem, "brick")
    sx, sz = lay["seed_col"]
    material[sx, 3, sz] = material_id(chem, "seed")


def _build_masks(n: int, lay: dict, breach_width: int):
    """Return unrotated `(breach, garden, pit)` masks for the canonical layout."""
    breach_mask = np.zeros((n, n), dtype=bool)
    breach_mask[lay["east"], lay["zb"] : lay["zb"] + breach_width] = True
    garden_mask = np.zeros((n, n), dtype=bool)
    for x, z in lay["beds"]:
        garden_mask[x, z] = True
    pit_mask = np.zeros((n, n), dtype=bool)
    pit_mask[lay["east"] + 1 : n - 1, 2 : n - 2] = True
    return breach_mask, garden_mask, pit_mask


def build_building_cells(
    grid: Config, chem: Chemistry, seed: int, side: int | None = None, breach_width: int = 2, n_bricks: int = 4
) -> tuple[Cells, np.ndarray, dict]:
    """Build one rotated dam task world with a solo garden spawn.

    Canonical layout (`side = 0`): water reservoir west on a rock
    floor, rock spill and dry soil beds in the middle, a rock east
    wall with a `breach_width`-cell breach on a rock sill, and a deep
    air pit beyond it. `n_bricks` bricks and one dry seed sit on beds.
    Returns `(cells, spawn_pos, meta)` with `y = 3` breach, garden
    soil, and pit masks in `(X, Z)` form.
    """
    validate_square_side(grid, "building", 14, 8)
    rng = np.random.default_rng(int(seed))
    if side is None:
        side = int(rng.integers(0, 4))
    side = int(side)
    if side not in (0, 1, 2, 3):
        raise ValueError(f"side must be 0, 1, 2, or 3, not {side}")
    if breach_width not in (1, 2):
        raise ValueError(f"breach_width must be 1 or 2, not {breach_width}")
    if n_bricks < 1:
        raise ValueError(f"n_bricks must be at least 1, not {n_bricks}")
    lay = _layout(grid, rng, n_bricks)
    n = grid.size_x
    base = initial_cells(grid, chem)
    material = np.array(base.material)
    _paint_canonical(material, chem, n, lay, breach_width)
    breach_mask, garden_mask, pit_mask = _build_masks(n, lay, breach_width)
    material = rotate_grid(material, side)
    breach_mask = rotate_mask(breach_mask, side)
    garden_mask = rotate_mask(garden_mask, side)
    pit_mask = rotate_mask(pit_mask, side)
    spawn_x, spawn_z = rot_point(lay["spawn"][0], lay["spawn"][1], side, n)
    cells = cells_from_material(base, chem, material)
    spawn = np.asarray([[spawn_x, 3, spawn_z]], dtype=np.int32)
    meta = {
        "breach_mask": breach_mask,
        "garden_soil_mask": garden_mask,
        "pit_mask": pit_mask,
        "side": side,
    }
    return cells, spawn, meta


def dam_standing(material, chem: Chemistry, breach_mask):
    """Return whether any breach cell at `y = 3` holds a solid material."""
    solid_mat = chem.state == SOLID
    return jnp.any(breach_mask & solid_mat[material[:, 3, :]])


def _breach_bricks(material, breach_mask, brick_id):
    """Return the brick count in breach cells at `y = 3`."""
    return ((material[:, 3, :] == brick_id) & breach_mask).sum()


def _step_update(carry, offset, genomes, chem, brain, cfg, breach_mask, garden_mask, brick_id, water_id, threshold):
    """Advance one scan step of the building rollout and update dam flags."""
    cur, food, alive, placed, retained, prev_bricks, prev_inv = carry
    next_state, metrics = step_world(cur, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks)
    row = next_state.cells.material[:, 3, :]
    bricks_now = _breach_bricks(next_state.cells.material, breach_mask, brick_id)
    inv_now = next_state.bodies.inv_has[0].sum()
    placed_new = placed | ((inv_now < prev_inv) & (bricks_now > prev_bricks))
    dam_now = dam_standing(next_state.cells.material, chem, breach_mask)
    wet = jnp.any(garden_mask & (row == water_id))
    retained_new = retained | ((offset >= threshold) & dam_now & wet)
    new_carry = (
        next_state,
        food + metrics["food_eaten"],
        alive + metrics["alive"].astype(jnp.float32),
        placed_new,
        retained_new,
        bricks_now,
        inv_now,
    )
    return new_carry, None


def _finalize_metrics(final, food, alive, placed, retained, chem, breach_mask):
    """Return final dam metrics from the scanned final state."""
    dam = dam_standing(final.cells.material, chem, breach_mask)
    water_retained = retained & dam
    return food, alive, placed, dam, water_retained, dam & water_retained


def make_building_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return one jitted rollout verifying the dam chain per world.

    Takes `(states, genomes, breach_masks, garden_masks)` with a
    leading worlds axis and returns `(food, alive_steps, placed,
    dam_standing, water_retained, building_verified)`. Food and
    alive steps have shape `(worlds, agents)`; the rest have shape
    `(worlds,)`. `dam_standing` needs a solid in a breach cell at
    `y = 3` in the final state; `water_retained` needs water on a
    garden bed at `y = 3` at step `>= min(150, steps - 1)` with the
    dam standing then; `building_verified` needs both at the end.
    """
    steps = int(steps)
    brick_id = material_id(chem, "brick")
    water_id = material_id(chem, "water")
    threshold = jnp.asarray(min(150, max(steps - 1, 0)), jnp.int32)

    def one_world(state, genomes, breach_mask, garden_mask):
        false = jnp.zeros((), jnp.bool_)

        def scan_body(carry, offset):
            return _step_update(
                carry, offset, genomes, chem, brain, cfg, breach_mask, garden_mask, brick_id, water_id, threshold
            )

        count = int(state.bodies.pos.shape[0])
        zero = jnp.zeros((count,), jnp.float32)
        init_carry = (
            state,
            zero,
            zero,
            false,
            false,
            _breach_bricks(state.cells.material, breach_mask, brick_id),
            state.bodies.inv_has[0].sum(),
        )
        (final, food, alive, placed, retained, _b, _i), _ = jax.lax.scan(
            scan_body, init_carry, jnp.arange(steps, dtype=jnp.int32), unroll=1
        )
        return _finalize_metrics(final, food, alive, placed, retained, chem, breach_mask)

    @jax.jit
    def run(states, genomes, breach_masks, garden_masks):
        return jax.vmap(one_world, in_axes=(0, 0, 0, 0))(states, genomes, breach_masks, garden_masks)

    return run
