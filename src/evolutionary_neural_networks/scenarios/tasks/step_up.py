"""Run the Stage 4 step-up task and check that the agent used a brick to reach the fruit (ADR 0013).

Fruit sits on a rock plateau two or three cells high. The agent must place a brick beside the wall and climb it.
Only food and survival count toward fitness.
"""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.tasks.grid_ops import mask_at
from evolutionary_neural_networks.scenarios.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import SOLID, Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world
from evolutionary_neural_networks.tensors import updated

__all__ = ["build_step_up_cells", "make_step_up_rollout", "step_up_chem"]


def step_up_chem(chem: Chemistry) -> Chemistry:
    """Return the chemistry with lasting, seedless fruit, and soil and bricks as firm as the ledge.

    Without `place` no food may be in reach. Seeds of the fruit would fall to the near floor. A body could push
    soft soil from a pit up into the apron as a step, or dig a brick into clay and push the clay there.
    """
    fruit, rock = material_id(chem, "fruit"), material_id(chem, "rock")
    firm = [material_id(chem, "soil"), material_id(chem, "brick")]
    return chem.replace(
        max_age=updated(chem.max_age, fruit, 0),
        emit_chance=updated(chem.emit_chance, fruit, 0.0),
        hardness=updated(chem.hardness, firm, chem.hardness[rock]),
        mass=updated(chem.mass, firm, chem.mass[rock]),
    )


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
    world = generate_world(grid, chem, seed, preset="step_up", side=side, ledge_height=ledge_height, n_bricks=n_bricks)
    return world.cells, world.spawn, world.metadata


def _apron_solids(material, apron_mask, solid_mat):
    """Return the solid count in apron cells at `y in {3, 4}`."""
    rows = solid_mat[material[..., 3:5, :].long()]
    return (rows & apron_mask.unsqueeze(-2)).sum(dim=(-3, -2, -1))


def make_step_up_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int, top_y: int):
    """Return a batched rollout verifying the step-up chain per world.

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

    def run(state, genomes, apron_mask, plateau_mask):
        food = torch.zeros_like(state.bodies.alive, dtype=torch.float32)
        alive = torch.zeros_like(food)
        placed = torch.zeros_like(food[..., 0], dtype=torch.bool)
        reached = torch.zeros_like(placed)
        inventory = state.bodies.inv_has[..., 0, :].sum(dim=-1)
        solids = _apron_solids(state.cells.material, apron_mask, solid_mat)
        for offset in range(steps):
            state, metrics = step_world(
                state, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks, policy=rollout_actions
            )
            food += metrics["food_eaten"]
            alive += metrics["alive"]
            new_inventory = state.bodies.inv_has[..., 0, :].sum(dim=-1)
            new_solids = _apron_solids(state.cells.material, apron_mask, solid_mat)
            placed |= (new_inventory < inventory) & (new_solids > solids)
            x, y, z = state.bodies.pos.unbind(dim=-1)
            on_plateau = mask_at(plateau_mask, x, z)
            reached |= placed & on_plateau[..., 0] & (y[..., 0] >= top_y)
            inventory, solids = new_inventory, new_solids

        final = state.cells.material
        standing = (apron_mask & solid_mat[final[..., 3, :].long()]).any(dim=(-2, -1))
        if top_y >= 6:
            standing &= (apron_mask & solid_mat[final[..., 4, :].long()]).any(dim=(-2, -1))
        verified = placed & standing & reached & (food[..., 0] >= 59.0)
        return food, alive, placed, standing, reached, verified

    return run
