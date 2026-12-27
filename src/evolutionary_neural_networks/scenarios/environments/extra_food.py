"""Scatter deterministic extra food cells on free dry ground columns after a biome builds its world."""

from __future__ import annotations

import math

import numpy as np

from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import scatter_food

EXTRA_FOODS = ("plant", "fruit", "seed")

__all__ = ["EXTRA_FOODS", "add_extra_food"]


def add_extra_food(
    material: np.ndarray,
    chem: Chemistry,
    seed: int,
    density: float,
    foods: tuple[str, ...] = EXTRA_FOODS,
) -> np.ndarray:
    """Return `material` with food placed on random dry solid or powder ground columns that have air above."""
    density = float(density)
    if not math.isfinite(density) or density < 0.0:
        raise ValueError(f"extra_food_density must be finite and 0 or more, got {density}")
    if density == 0.0:
        return material
    return scatter_food(material, chem, seed, density, foods)
