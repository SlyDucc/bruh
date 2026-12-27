"""Spawn cells for seeded worlds: spread evenly over the map, or clustered around one seeded anchor."""

from __future__ import annotations

import numpy as np

from evolutionary_neural_networks.matter.agents.bodies import is_passable
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import as_numpy

__all__ = ["SPAWN_LAYOUTS", "cluster_spawns", "safe_spawn_cells", "safe_spawn_spots", "spread_spawns"]

SPAWN_LAYOUTS = ("spread", "cluster")


def safe_spawn_spots(cells: Cells, chem: Chemistry) -> np.ndarray:
    """Return every interior passable cell above a solid floor that is not fire or water, in row-major order.

    The result is empty when no cell qualifies.
    """
    material = as_numpy(cells.material, dtype=np.uint8)
    passable = as_numpy(is_passable(cells.material, chem), dtype=bool)
    fire_id = chem.names.index("fire")
    water_id = chem.names.index("water")
    below_passable = np.ones_like(passable)
    below_passable[:, 1:, :] = passable[:, :-1, :]
    below_material = np.pad(material, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1, :]
    interior = np.zeros_like(passable)
    interior[1:-1, 1:-1, 1:-1] = True
    safe = interior & passable & ~below_passable & (below_material != fire_id) & (below_material != water_id)
    safe &= (material != fire_id) & (material != water_id)
    return np.argwhere(safe).astype(np.int32)


def safe_spawn_cells(cells: Cells, chem: Chemistry, count: int) -> np.ndarray:
    """Return the safe spawn cells of `safe_spawn_spots`, raising when fewer than `count` qualify."""
    spots = safe_spawn_spots(cells, chem)
    if len(spots) < count:
        raise ValueError(f"only {len(spots)} spawn cells for {count} agents on this grid and seed")
    return spots


def spread_spawns(spots: np.ndarray, count: int) -> np.ndarray:
    """Return `count` cells picked evenly along the row-major order of `spots`."""
    if count == 1:
        picks = [len(spots) // 2]
    else:
        picks = np.rint(np.linspace(0, len(spots) - 1, count)).astype(int)
    return spots[picks]


def cluster_spawns(spots: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return the `count` cells of `spots` nearest to one seeded anchor cell, so the group starts together.

    Distance is measured on the floor plane; ties keep row-major order.
    """
    anchor = spots[int(np.random.default_rng(int(seed)).integers(len(spots)))]
    reach = np.maximum(np.abs(spots[:, 0] - anchor[0]), np.abs(spots[:, 2] - anchor[2]))
    return spots[np.sort(np.argsort(reach, kind="stable")[:count])]
