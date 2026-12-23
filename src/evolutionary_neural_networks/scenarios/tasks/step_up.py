"""Step-up ledge building task family (ADR 0013 Stage 4 redesign).

Fruit sits on an undiggable rock plateau two or three cells high, unreachable without placing a carryable brick in the
clear apron against the wall and climbing onto it. There is no shaping reward for placing: `place` pays only through
reached fruit. The layout rotates by `side` quarter turns. Material names live only here.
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

__all__ = ["build_step_up_cells", "make_step_up_rollout", "step_up_chem"]


def step_up_chem(chem: Chemistry) -> Chemistry:
    """Return the chemistry with lasting, seedless fruit, and soil and bricks as firm as the ledge.

    Without `place` no food may be in reach. Seeds of the fruit would fall to the near floor. A body could push
    soft soil from a pit up into the apron as a step, or dig a brick into clay and push the clay there.
    """
    fruit, rock = material_id(chem, "fruit"), material_id(chem, "rock")
    firm = jnp.asarray([material_id(chem, "soil"), material_id(chem, "brick")])
    return chem.replace(
        max_age=chem.max_age.at[fruit].set(0),
        emit_chance=chem.emit_chance.at[fruit].set(0.0),
        hardness=chem.hardness.at[firm].set(chem.hardness[rock]),
        mass=chem.mass.at[firm].set(chem.mass[rock]),
    )


def _layout(grid: Config, chem: Chemistry, rng: np.random.Generator, ledge_height: int, n_bricks: int) -> dict:
    """Return canonical (side 0) landmarks: ledge, orchard, bricks, spawn."""
    n = grid.size_x
    ledge_x = n // 2 + 1 + int(rng.integers(-1, 2))
    top_y = 3 + ledge_height
    near_cols = [(x, z) for x in range(2, ledge_x - 1) for z in range(2, n - 2)]
    if len(near_cols) < 2:
        raise ValueError("grid too small for a near floor beside the ledge")
    spawn_idx = int(rng.permutation(len(near_cols))[0])
    spawn = near_cols[spawn_idx]
    brick_cols = [c for i, c in enumerate(near_cols) if i != spawn_idx]
    count = min(int(n_bricks), len(brick_cols))
    bricks = [brick_cols[int(i)] for i in rng.permutation(len(brick_cols))[:count]]
    orchard_cols = [(x, z) for x in range(ledge_x + 1, n - 1) for z in range(1, n - 1)]
    if len(orchard_cols) < 12:
        raise ValueError("grid too small for a twelve-fruit orchard on the plateau")
    orchard = [orchard_cols[int(i)] for i in rng.permutation(len(orchard_cols))[:12]]
    second = [orchard[int(i)] for i in rng.permutation(len(orchard))[:6]]
    return {
        "ledge_x": ledge_x,
        "top_y": top_y,
        "spawn": spawn,
        "bricks": bricks,
        "orchard": orchard,
        "second": second,
    }


def _paint_canonical(material, chem: Chemistry, grid: Config, lay: dict) -> None:
    n, ledge_x, top_y = grid.size_x, lay["ledge_x"], lay["top_y"]
    material[1:-1, 1:3, 1:-1] = material_id(chem, "soil")
    material[ledge_x : n - 1, 3:top_y, 1 : n - 1] = material_id(chem, "rock")
    for x, z in lay["orchard"]:
        material[x, top_y, z] = material_id(chem, "fruit")
    for x, z in lay["second"]:
        if top_y + 1 < grid.size_y - 1:
            material[x, top_y + 1, z] = material_id(chem, "fruit")
    for x, z in lay["bricks"]:
        material[x, 3, z] = material_id(chem, "brick")


def build_step_up_cells(
    grid: Config,
    chem: Chemistry,
    seed: int,
    side: int | None = None,
    ledge_height: int = 2,
    n_bricks: int = 14,
) -> tuple[Cells, np.ndarray, dict]:
    """Build one rotated step-up ledge world with a solo near-floor spawn.

    Canonical layout (`side = 0`): flat soil floor, a rock plateau
    on the east side `ledge_height` cells high with a clear landing
    lip on top, a clear one-cell apron against the wall, scattered
    carryable bricks on the near floor (never in the apron, never
    at spawn), and a fruit orchard on the plateau. Returns
    `(cells, spawn_pos, meta)` where `meta` holds rotated `(X, Z)`
    `apron_mask` and `plateau_mask` plus `top_y` and `ledge_height`.
    """
    validate_square_side(grid, "step-up", 12, 10)
    if ledge_height not in (2, 3):
        raise ValueError(f"ledge_height must be 2 or 3, not {ledge_height}")
    if n_bricks < 1:
        raise ValueError(f"n_bricks must be at least 1, not {n_bricks}")
    rng = np.random.default_rng(int(seed))
    if side is None:
        side = int(rng.integers(0, 4))
    side = int(side)
    if side not in (0, 1, 2, 3):
        raise ValueError(f"side must be 0, 1, 2, or 3, not {side}")
    lay = _layout(grid, chem, rng, ledge_height, n_bricks)
    n = grid.size_x
    ledge_x = lay["ledge_x"]
    top_y = lay["top_y"]
    base = initial_cells(grid, chem)
    material = np.array(base.material)
    _paint_canonical(material, chem, grid, lay)
    apron_mask = np.zeros((n, n), dtype=bool)
    apron_mask[ledge_x - 1, 1 : n - 1] = True
    plateau_mask = np.zeros((n, n), dtype=bool)
    plateau_mask[ledge_x : n - 1, 1 : n - 1] = True
    material = rotate_grid(material, side)
    apron_mask = rotate_mask(apron_mask, side)
    plateau_mask = rotate_mask(plateau_mask, side)
    spawn_x, spawn_z = rot_point(lay["spawn"][0], lay["spawn"][1], side, n)
    cells = cells_from_material(base, chem, material)
    spawn = np.asarray([[spawn_x, 3, spawn_z]], dtype=np.int32)
    meta = {
        "apron_mask": apron_mask,
        "plateau_mask": plateau_mask,
        "top_y": int(top_y),
        "ledge_height": int(ledge_height),
        "side": side,
    }
    return cells, spawn, meta


def _apron_solids(material, apron_mask, solid_mat):
    """Return the solid count in apron cells at `y in {3, 4}`."""
    rows = solid_mat[material[:, 3:5, :]]
    return (rows & apron_mask[:, None, :]).sum()


def _step_update(carry, offset, genomes, chem, brain, cfg, apron_mask, plateau_mask, solid_mat, top_y):
    cur, food, alive, placed, reached, prev_inv, prev_solids = carry
    next_state, metrics = step_world(cur, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks)
    inv_now = next_state.bodies.inv_has[0].sum()
    solids_now = _apron_solids(next_state.cells.material, apron_mask, solid_mat)
    placed_new = placed | ((inv_now < prev_inv) & (solids_now > prev_solids))
    pos = next_state.bodies.pos[0]
    shape_x, shape_z = plateau_mask.shape
    on_plateau = plateau_mask[jnp.clip(pos[0], 0, shape_x - 1), jnp.clip(pos[2], 0, shape_z - 1)]
    reached_new = reached | (placed_new & on_plateau & (pos[1] >= top_y))
    new_carry = (
        next_state,
        food + metrics["food_eaten"],
        alive + metrics["alive"].astype(jnp.float32),
        placed_new,
        reached_new,
        inv_now,
        solids_now,
    )
    return new_carry, None


def _finalize_metrics(final, food, alive, placed, reached, apron_mask, solid_mat, top_y):
    """Return final step-up metrics from the scanned final state."""
    final_mat = final.cells.material
    standing = jnp.any(apron_mask & solid_mat[final_mat[:, 3, :]])
    if top_y >= 6:
        standing = standing & jnp.any(apron_mask & solid_mat[final_mat[:, 4, :]])
    verified = placed & standing & reached & (food[0] >= 59.0)
    return food, alive, placed, standing, reached, verified


def make_step_up_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int, top_y: int):
    """Return one jitted rollout verifying the step-up chain per world.

    Takes `(states, genomes, apron_masks, plateau_masks)` with a
    leading worlds axis and returns `(food, alive_steps,
    placed_in_apron, step_standing, reached_ledge,
    building_verified)`. Placement counts when carried items drop
    while solid apron cells at `y in {3, 4}` increase. Standing
    needs a solid apron cell at `y = 3` in the final state, plus
    one at `y = 4` when `top_y >= 6`. Reached needs the body at or
    above `top_y` inside plateau columns after a placement, so a
    mid-air jump over a floor brick never counts. Verified needs
    all three plus at least one fruit of food in that world.
    """
    steps = int(steps)
    top_y = int(top_y)
    solid_mat = chem.state == SOLID

    def one_world(state, genomes, apron_mask, plateau_mask):
        def scan_body(carry, offset):
            return _step_update(carry, offset, genomes, chem, brain, cfg, apron_mask, plateau_mask, solid_mat, top_y)

        count = int(state.bodies.pos.shape[0])
        zero = jnp.zeros((count,), jnp.float32)
        false = jnp.zeros((), jnp.bool_)
        init_carry = (
            state,
            zero,
            zero,
            false,
            false,
            state.bodies.inv_has[0].sum(),
            _apron_solids(state.cells.material, apron_mask, solid_mat),
        )
        (final, food, alive, placed, reached, _inv, _sol), _ = jax.lax.scan(
            scan_body, init_carry, jnp.arange(steps, dtype=jnp.int32), unroll=1
        )
        return _finalize_metrics(final, food, alive, placed, reached, apron_mask, solid_mat, top_y)

    @jax.jit
    def run(states, genomes, apron_masks, plateau_masks):
        return jax.vmap(one_world, in_axes=(0, 0, 0, 0))(states, genomes, apron_masks, plateau_masks)

    return run
