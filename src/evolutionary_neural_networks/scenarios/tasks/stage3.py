"""Stage 3 tool/terrain-use task family and verified chain rollout (ADR 0013).

Solo worlds on a rotated irrigation depth task: a rock basin of
water behind a one-cell clay berm, a dry soil terrace holding one
dry seed. The basin side and berm offset vary per seed, so no
blind route can be memorized. Material names live only here.
Fitness downstream is food plus survival only; the rollout also
verifies the causal chain dug -> flooded -> grew with traced
terrace and berm masks, under one compile for all orientations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.grid_ops import (
    cells_from_material,
    rot_point,
    rotate_grid,
    rotate_mask,
    validate_square_side,
)
from evolutionary_neural_networks.scenarios.tasks.ecosystem import material_id

__all__ = ["build_stage3_cells", "make_stage3_rollout", "stage3_flags"]


def build_stage3_cells(
    grid: Config, chem: Chemistry, seed: int, side: int | None = None
) -> tuple[Cells, np.ndarray, dict]:
    """Build one rotated depth-task world with a solo spawn.

    Canonical layout has the basin west (`side = 0`): rock floor
    under basin and berm, two-deep water, rock walls and a rock cap
    over the one-high clay berm, dry soil terrace east with one dry
    seed. The berm column jitters by one cell from `seed`. Returns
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


def stage3_flags(material, chem: Chemistry, berm_mask, terrace_mask, dug, water, growth, prev_edible):
    """Return cumulative `(dug, water, growth, chain, edible)` for one state.

    A berm cell that is neither clay nor soil counts as dug (passive
    powder flow turns berm clay to soil next to water within ticks),
    terrace water after digging counts as flooded, and an edible
    gain on the terrace after flooding counts as growth. `chain` is
    all three cumulative flags together.
    """
    row = material[:, 3, :]
    dug_new = dug | jnp.any(berm_mask & (row != material_id(chem, "clay")) & (row != material_id(chem, "soil")))
    water_new = water | (dug_new & jnp.any(terrace_mask & (row == material_id(chem, "water"))))
    edible = (
        ((row == material_id(chem, "seed")) | (row == material_id(chem, "plant")) | (row == material_id(chem, "fruit")))
        & terrace_mask
    ).sum()
    growth_new = growth | (water_new & (edible > prev_edible))
    return dug_new, water_new, growth_new, dug_new & water_new & growth_new, edible


def _stage3_counts(material, terrace_mask, seed_id, plant_id, fruit_id):
    """Return `(edible, seedplant, plant_any)` counts on the terrace row."""
    row = material[:, 3, :]
    edible = ((row == seed_id) | (row == plant_id) | (row == fruit_id)) & terrace_mask
    seedplant = ((row == seed_id) | (row == plant_id)) & terrace_mask
    plant_any = jnp.any(terrace_mask & (row == plant_id))
    return edible.sum(), seedplant.sum(), plant_any


def _step_update(carry, offset, genomes, chem, brain, cfg, berm_mask, terrace_mask, ids):
    """Advance one scan step of the stage3 rollout and update chain flags."""
    cur, food, alive, dug, water, growth, placed, sprouted, prev_ed, prev_sp, prev_pl, prev_inv, _chain = carry
    next_state, metrics = step_world(cur, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks)
    dug_new, water_new, growth_new, chain_new, _flag_edible = stage3_flags(
        next_state.cells.material, chem, berm_mask, terrace_mask, dug, water, growth, prev_ed
    )
    edible, seedplant, plant_any = _stage3_counts(next_state.cells.material, terrace_mask, *ids)
    inv0 = next_state.bodies.inv_has[0, 0]
    placed_new = placed | (prev_inv & ~inv0 & (seedplant > prev_sp))
    sprouted_new = sprouted | (plant_any & ~prev_pl)
    new_carry = (
        next_state,
        food + metrics["food_eaten"],
        alive + metrics["alive"].astype(jnp.float32),
        dug_new,
        water_new,
        growth_new,
        placed_new,
        sprouted_new,
        edible,
        seedplant,
        plant_any,
        inv0,
        chain_new,
    )
    return new_carry, None


def make_stage3_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return one jitted rollout verifying the irrigation chain per world.

    Takes `(states, genomes, berm_masks, terrace_masks)` with a
    leading worlds axis and returns `(food, alive_steps, berm_dug,
    water_in_terrace, irrigated_growth, seed_placed, plant_sprouted,
    chain_verified)`. Food and alive steps have shape `(worlds,
    agents)`; the chain flags have shape `(worlds,)`.
    """
    steps = int(steps)
    seed_id = material_id(chem, "seed")
    plant_id = material_id(chem, "plant")
    fruit_id = material_id(chem, "fruit")

    def one_world(state, genomes, berm_mask, terrace_mask):
        edible0, seedplant0, plant0 = _stage3_counts(state.cells.material, terrace_mask, seed_id, plant_id, fruit_id)
        false = jnp.zeros((), jnp.bool_)

        def scan_body(carry, offset):
            return _step_update(
                carry, offset, genomes, chem, brain, cfg, berm_mask, terrace_mask, (seed_id, plant_id, fruit_id)
            )

        count = int(state.bodies.pos.shape[0])
        zero = jnp.zeros((count,), jnp.float32)
        init_carry = (
            state,
            zero,
            zero,
            false,
            false,
            false,
            false,
            false,
            edible0,
            seedplant0,
            plant0,
            state.bodies.inv_has[0, 0],
            false,
        )
        (final, food, alive, dug, water, growth, placed, sprouted, _e, _s, _p, _i, chain), _ = jax.lax.scan(
            scan_body, init_carry, jnp.arange(steps, dtype=jnp.int32), unroll=1
        )
        return food, alive, dug, water, growth, placed, sprouted, chain

    @jax.jit
    def run(states, genomes, berm_masks, terrace_masks):
        return jax.vmap(one_world, in_axes=(0, 0, 0, 0))(states, genomes, berm_masks, terrace_masks)

    return run
