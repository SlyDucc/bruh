"""Run the Stage 3 irrigation task and check the dig, flood, plant and sprout sequence (ADR 0013).

Sim varies the basin side and berm offset by seed. The rollout uses the rotated masks to verify the sequence.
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
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world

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
    world = generate_world(grid, chem, seed, preset="stage3", side=side)
    return world.cells, world.spawn, world.metadata


def _flooded(before, after, chem, berm_mask, terrace_mask):
    """Check transfer across an open berm even when water moves several cells between samples.

    Liquid alone can disappear by evaporation and appear as rain.
    The combined count can change when vapor drifts over the berm. Check both.
    """
    water, vapor = material_id(chem, "water"), material_id(chem, "vapor")

    def crossed(start, end):
        change = end.sum(dim=-2, dtype=torch.int32) - start.sum(dim=-2, dtype=torch.int32)
        released = torch.where(terrace_mask, 0, change).sum(dim=(-2, -1)) < 0
        received = torch.where(terrace_mask, change, 0).sum(dim=(-2, -1)) > 0
        return released & received

    start, end = before.material == water, after.material == water
    liquid = crossed(start, end)
    total = crossed(start | (before.material == vapor), end | (after.material == vapor))
    row = after.material[..., 3, :]
    opened = (berm_mask & ((row == water) | (row == material_id(chem, "air")))).any(dim=(-2, -1))
    arrived = (terrace_mask & ~start[..., 3, :] & end[..., 3, :]).any(dim=(-2, -1))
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
    berm_mask = torch.as_tensor(berm_mask, device=before.material.device)
    terrace_mask = torch.as_tensor(terrace_mask, device=before.material.device)
    dug, wet, placed, sprouted, pending = progress
    dig, place, x, y, z, original, deposited = events
    seed = material_id(chem, "seed")
    plant = material_id(chem, "plant")
    earth = (original == material_id(chem, "clay")) | (original == material_id(chem, "soil"))
    dug = dug | (dig & earth & (y == 3) & mask_at(berm_mask, x, z)).any(dim=-1)
    flooded = _flooded(before, after, chem, berm_mask, terrace_mask)
    planted = place & (deposited == seed)
    qualified = wet & (planted & (y == 3) & mask_at(terrace_mask, x, z)).any(dim=-1)
    was_seed, is_seed = before.material == seed, after.material == seed
    grid = (-3, -2, -1)
    sole_seed = was_seed.sum(dim=grid) + planted.sum(dim=-1) == 1
    tracked = (pending | qualified) & sole_seed
    left = is_seed.sum(dim=grid)
    grew = (after.material == plant).sum(dim=grid) > (before.material == plant).sum(dim=grid)
    same = (after.age * is_seed).amax(dim=grid) >= (before.age * was_seed).amax(dim=grid)
    sprouted = sprouted | (tracked & (left == 0) & grew)
    pending = tracked & (left == 1) & same
    return dug, wet | (dug & flooded), placed | qualified, sprouted, pending


def make_stage3_rollout(chem: Chemistry, brain, cfg: WorldConfig, steps: int):
    """Return per-agent food and survival plus the six per-world irrigation flags."""

    def run(state, genomes, berm_mask, terrace_mask):
        food = torch.zeros_like(state.bodies.alive, dtype=torch.float32)
        alive = torch.zeros_like(food)
        progress = (torch.zeros_like(food[..., 0], dtype=torch.bool),) * 5
        for offset in range(int(steps)):
            before = state.cells
            state, metrics = step_world(
                state,
                genomes,
                chem,
                brain,
                cfg,
                rate_tick=offset * cfg.physics_ticks,
                policy=rollout_actions,
                record_events=True,
            )
            progress = stage3_flags(
                before, state.cells, chem, berm_mask, terrace_mask, metrics["action_events"], progress
            )
            food += metrics["food_eaten"]
            alive += metrics["alive"]
        dug, wet, placed, sprouted, _ = progress
        growth = wet & sprouted
        return food, alive, dug, wet, growth, placed, sprouted, dug & wet & placed & growth

    return run
