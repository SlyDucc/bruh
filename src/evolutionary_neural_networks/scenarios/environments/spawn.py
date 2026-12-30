"""Choose safe starting cells by spread, proximity to a seeded anchor or random sampling."""

from __future__ import annotations

import numpy as np

from evolutionary_neural_networks.sim_adapter.cells import Cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import choose_spawns, safe_spawn_spots, sample_spawns

__all__ = ["SPAWN_LAYOUTS", "cluster_spawns", "safe_spawn_cells", "safe_spawn_spots", "spawn_pos", "spread_spawns"]

SPAWN_LAYOUTS = ("spread", "cluster", "random")


def spawn_pos(cells: Cells, chem: Chemistry, count: int, layout: str = "spread", seed: int = 0) -> np.ndarray:
    """Return the same safe starts for training and replay, independent of evaluation order."""
    if layout not in SPAWN_LAYOUTS:
        raise ValueError(f"unknown spawn layout {layout!r}; choices: {', '.join(SPAWN_LAYOUTS)}")
    spots = safe_spawn_cells(cells, chem, count)
    if layout == "cluster":
        return cluster_spawns(spots, count, seed)
    if layout == "random":
        return sample_spawns(spots, count, seed)
    return spread_spawns(spots, count)


def safe_spawn_cells(cells: Cells, chem: Chemistry, count: int) -> np.ndarray:
    """Return the safe spawn cells of `safe_spawn_spots`, raising when fewer than `count` qualify."""
    spots = safe_spawn_spots(cells, chem)
    if len(spots) < count:
        raise ValueError(f"only {len(spots)} spawn cells for {count} agents on this grid and seed")
    return spots


def spread_spawns(spots: np.ndarray, count: int) -> np.ndarray:
    """Return `count` cells picked evenly along the row-major order of `spots`."""
    return choose_spawns(spots, count)


def cluster_spawns(spots: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return the cells nearest one seeded anchor so the group starts together."""
    return choose_spawns(spots, count, cluster=True, seed=seed)
