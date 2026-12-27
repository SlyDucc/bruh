"""Run the water-retention dam task and measure whether the dam holds (ADR 0012 Slice 9b).

A reservoir drains through a breach in the garden wall unless the agent plugs it with bricks.
Trapped water irrigates the garden seed. The agent gets no bonus for placing a brick.
"""

from __future__ import annotations

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id
from evolutionary_neural_networks.scenarios.world import WorldConfig, step_world
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import SOLID, Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world

__all__ = ["build_building_cells", "dam_standing", "make_building_rollout"]

# With both breach cells shut from the start, at least 27 of the 36 water cells stay behind the dam for 500 steps.
RETAINED_SHARE = 0.25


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
    world = generate_world(grid, chem, seed, preset="building", side=side, breach_width=breach_width, n_bricks=n_bricks)
    return world.cells, world.spawn, world.metadata


def dam_standing(material, chem: Chemistry, breach_mask):
    """Return whether solid material fills every breach cell at `y = 3`."""
    breach_mask = torch.as_tensor(breach_mask, device=material.device)
    solid = chem.state[material[..., 3, :].long()] == SOLID
    return (solid | ~breach_mask).all(dim=(-2, -1))


def _breach_bricks(material, breach_mask, brick_id):
    """Return the brick count in breach cells at `y = 3`."""
    return ((material[..., 3, :] == brick_id) & breach_mask).sum(dim=(-2, -1))


def _water_behind(material, pit_mask, water_id):
    """Return the count of water cells that are not in the pit."""
    return ((material == water_id) & ~pit_mask.unsqueeze(-2)).sum(dim=(-3, -2, -1))


def make_building_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return a batched rollout verifying the dam per world.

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

    def run(state, genomes, breach_mask, pit_mask):
        food = torch.zeros_like(state.bodies.alive, dtype=torch.float32)
        alive = torch.zeros_like(food)
        placed = torch.zeros_like(food[..., 0], dtype=torch.bool)
        held = torch.zeros_like(placed, dtype=torch.int32)
        start_water = _water_behind(state.cells.material, pit_mask, water_id)
        bricks = _breach_bricks(state.cells.material, breach_mask, brick_id)
        inventory = state.bodies.inv_has[..., 0, :].sum(dim=-1)
        for offset in range(steps):
            state, metrics = step_world(
                state, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks, policy=rollout_actions
            )
            food += metrics["food_eaten"]
            alive += metrics["alive"]
            new_bricks = _breach_bricks(state.cells.material, breach_mask, brick_id)
            new_inventory = state.bodies.inv_has[..., 0, :].sum(dim=-1)
            placed |= (new_inventory < inventory) & (new_bricks > bricks)
            held = torch.where(dam_standing(state.cells.material, chem, breach_mask), held + 1, 0)
            bricks, inventory = new_bricks, new_inventory

        dam = held >= hold_steps
        retained = _water_behind(state.cells.material, pit_mask, water_id) >= RETAINED_SHARE * start_water
        return food, alive, placed, dam, retained, dam & retained

    return run
