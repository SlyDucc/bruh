"""Scatter deterministic extra food cells on free dry ground columns after a biome builds its world."""

from __future__ import annotations

import math

import numpy as np

from evolutionary_neural_networks.matter.chemistry import POWDER, SOLID
from evolutionary_neural_networks.tensors import as_numpy

EXTRA_FOODS = ("plant", "fruit", "seed")
FOOD_SEED_SALT = 7919

__all__ = ["EXTRA_FOODS", "FOOD_SEED_SALT", "add_extra_food"]


def add_extra_food(
    material: np.ndarray,
    chem,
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
    empty = as_numpy(chem.empty)
    state = as_numpy(chem.state)
    edible = as_numpy(chem.edible) > 0
    inner = material[1:-1, 1:-1, 1:-1]
    filled = ~empty[inner]
    height = inner.shape[1]
    top = np.where(filled.any(axis=1), height - 1 - np.argmax(filled[:, ::-1, :], axis=1), -1)
    xs, zs = np.nonzero((top >= 0) & (top < height - 1))
    ys = top[xs, zs]
    ground = inner[xs, ys, zs]
    # Soil and sand are powders, so include both solid and powder surfaces.
    standable = (state[ground] == SOLID) | (state[ground] == POWDER)
    ok = standable & ~edible[ground] & empty[inner[xs, ys + 1, zs]]
    xs, ys, zs = xs[ok], ys[ok], zs[ok]
    count = min(len(xs), round(density * inner.shape[0] * inner.shape[2]))
    if count == 0:
        return material.copy()
    rng = np.random.default_rng(int(seed) + FOOD_SEED_SALT)
    picks = rng.permutation(len(xs))[:count]
    ids = np.array([chem.names.index(name) for name in foods], dtype=material.dtype)
    out = material.copy()
    out[xs[picks] + 1, ys[picks] + 2, zs[picks] + 1] = ids[np.arange(count) % len(ids)]
    return out
