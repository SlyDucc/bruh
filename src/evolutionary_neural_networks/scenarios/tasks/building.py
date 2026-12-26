"""Water-retention dam building task family (ADR 0012 Slice 9b).

A walled western reservoir drains through a two-cell breach in the eastern garden wall into a deep pit unless the
agent plugs it with carried bricks; the backed-up water irrigates the seed in the garden beds. There is no hand-coded
shelter bonus: `place` pays only through water retention and the life pass. The layout rotates by `side` quarter turns
so no blind route can be memorized. Material names live only here.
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
from sim.schema.base import SOLID

__all__ = ["build_building_cells", "dam_standing", "make_building_rollout"]

# With both breach cells shut from the start, at least 27 of the 36 water cells stay behind the dam for 500 steps.
RETAINED_SHARE = 0.25


def _layout(grid: Config, rng: np.random.Generator, n_bricks: int, breach_width: int) -> dict:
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
    # The walls beside the reservoir run through the beds. Beds in or behind them get no light, water, or visitors.
    open_beds = [(x, z) for (x, z) in sorted(bed_set) if zc - 3 <= z <= zc + 2 and (x, z) != spawn]
    dry = [(x, z) for (x, z) in open_beds if x >= east - 2 and z in (zc - 3, zc + 2)]
    seed_col = dry[int(rng.integers(len(dry)))]
    approach = {(x, zb) for x in range(5, east)}
    approach.update((east - 1, z) for z in range(zb, zb + breach_width))
    near = [(x, z) for (x, z) in open_beds if x >= east - 3 and zb - 2 <= z <= zb + 3 and (x, z) != seed_col]
    rng.shuffle(near)
    other = [bed for bed in open_beds if bed not in near and bed != seed_col]
    extra = [(east - 3, z) for z in range(zc - 2, zc + 2)]
    bricks = [bed for bed in near + other + extra if bed not in approach][:n_bricks]
    if len(bricks) < n_bricks:
        raise ValueError(f"garden too small to place {n_bricks} bricks near the breach")
    return {
        "zc": zc,
        "east": east,
        "zb": zb,
        "res_z0": zc - 3,
        "res_z1": zc + 2,
        "beds": sorted(bed_set.union(bricks)),
        "spawn": spawn,
        "bricks": bricks,
        "seed_col": seed_col,
    }


def _paint_canonical(material, chem: Chemistry, n: int, lay: dict, breach_width: int) -> None:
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
    lay = _layout(grid, rng, n_bricks, breach_width)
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
    """Return whether solid material fills every breach cell at `y = 3`."""
    solid = chem.state[material[:, 3, :]] == SOLID
    return jnp.all(solid | ~breach_mask)


def _breach_bricks(material, breach_mask, brick_id):
    """Return the brick count in breach cells at `y = 3`."""
    return ((material[:, 3, :] == brick_id) & breach_mask).sum()


def _water_behind(material, pit_mask, water_id):
    """Return the count of water cells that are not in the pit."""
    return ((material == water_id) & ~pit_mask[:, None, :]).sum()


def _step_update(carry, offset, genomes, chem, brain, cfg, breach_mask, brick_id):
    cur, food, alive, placed, held, prev_bricks, prev_inv = carry
    next_state, metrics = step_world(cur, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks)
    bricks_now = _breach_bricks(next_state.cells.material, breach_mask, brick_id)
    inv_now = next_state.bodies.inv_has[0].sum()
    new_carry = (
        next_state,
        food + metrics["food_eaten"],
        alive + metrics["alive"].astype(jnp.float32),
        placed | ((inv_now < prev_inv) & (bricks_now > prev_bricks)),
        jnp.where(dam_standing(next_state.cells.material, chem, breach_mask), held + 1, 0),
        bricks_now,
        inv_now,
    )
    return new_carry, None


def make_building_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return one jitted rollout verifying the dam per world.

    Takes `(states, genomes, breach_masks, pit_masks)` with a leading worlds axis and returns `(food, alive_steps,
    placed, dam_standing, water_retained, building_verified)`. Food and alive steps have shape `(worlds, agents)`; the
    rest have shape `(worlds,)`. `dam_standing` needs every breach cell shut for the last half of the steps: one open
    cell drains the reservoir, but water can stay for a while, so a breach shut late proves little. `water_retained`
    needs `RETAINED_SHARE` of the first water outside the pit at the end, because a dam that shuts after the water is
    gone holds nothing. `building_verified` needs both.
    """
    steps = int(steps)
    brick_id = material_id(chem, "brick")
    water_id = material_id(chem, "water")
    hold_steps = max(steps // 2, 1)

    def one_world(state, genomes, breach_mask, pit_mask):
        def scan_body(carry, offset):
            return _step_update(carry, offset, genomes, chem, brain, cfg, breach_mask, brick_id)

        count = int(state.bodies.pos.shape[0])
        zero = jnp.zeros((count,), jnp.float32)
        init_carry = (
            state,
            zero,
            zero,
            jnp.zeros((), jnp.bool_),
            jnp.zeros((), jnp.int32),
            _breach_bricks(state.cells.material, breach_mask, brick_id),
            state.bodies.inv_has[0].sum(),
        )
        (final, food, alive, placed, held, _b, _i), _ = jax.lax.scan(
            scan_body, init_carry, jnp.arange(steps, dtype=jnp.int32), unroll=1
        )
        dam = held >= hold_steps
        start_water = _water_behind(state.cells.material, pit_mask, water_id)
        end_water = _water_behind(final.cells.material, pit_mask, water_id)
        retained = end_water >= RETAINED_SHARE * start_water
        return food, alive, placed, dam, retained, dam & retained

    @jax.jit
    def run(states, genomes, breach_masks, pit_masks):
        return jax.vmap(one_world, in_axes=(0, 0, 0, 0))(states, genomes, breach_masks, pit_masks)

    return run
