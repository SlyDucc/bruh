"""Stage 1 world where the senses pay: level soil, scattered food, and holes that hold a careless agent (ADR 0035)."""

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import generate_world
from evolutionary_neural_networks.sim_adapter.step import hydrate_cells
from evolutionary_neural_networks.tensors import as_numpy

from .extra_food import EXTRA_FOODS, add_extra_food

__all__ = ["build_sinkhole_cells"]

_HOLE_SHARE, _FOOD_SHARE = 0.06, 0.03
_SIZE, _GAP, _DEPTH = 2, 3, 3
_MOISTURE = 0.45
_AGE_STREAM, _MAX_AGE_SHARE = 0x5A17, 0.80


def _dig_holes(draw: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Return a mask of 2 by 2 holes on about 6% of the interior columns, three or more cells apart.

    Holes also touch the outer walls. Otherwise the outer columns are a safe lane that an agent can circle blindly.
    """
    holes = np.zeros(shape, dtype=bool)
    corners = [(x, z) for x in range(shape[0] - _SIZE + 1) for z in range(shape[1] - _SIZE + 1)]
    left = max(1, round(holes.size * _HOLE_SHARE / _SIZE**2))
    for index in draw.permutation(len(corners)):
        if left == 0:
            break
        x, z = corners[int(index)]
        if not holes[max(0, x - _GAP) : x + _SIZE + _GAP, max(0, z - _GAP) : z + _SIZE + _GAP].any():
            holes[x : x + _SIZE, z : z + _SIZE] = True
            left -= 1
    return holes


def _scatter_food(draw: np.random.Generator, layer: np.ndarray, free: np.ndarray, ids: dict[str, int]) -> None:
    """Put equal counts of each food on free columns of one `(X, Z)` layer."""
    total = max(3, round(layer.size * _FOOD_SHARE))
    for index, name in enumerate(EXTRA_FOODS):
        xs, zs = np.nonzero(free)
        picks = draw.permutation(len(xs))[: total // 3 + (index < total % 3)]
        layer[xs[picks], zs[picks]] = ids[name]
        free[xs[picks], zs[picks]] = False


def build_sinkhole_cells(grid: Config, chem: Chemistry, seed: int, extra_food_density: float = 0.0) -> Cells:
    """Level soil with scattered food and rock sinkholes that hold an agent that walks in without looking.

    A body climbs one cell and cannot dig rock, so it starves in a hole that is three cells deep.
    The water at the bottom keeps spawn cells out of the holes.
    """
    draw = np.random.default_rng(int(seed))
    ids = {name: chem.names.index(name) for name in ("air", "soil", "rock", "water", *EXTRA_FOODS)}
    material = as_numpy(generate_world(grid, chem, preset="blank").cells.material).copy()
    inner = material[1:-1, :, 1:-1]
    top = min(4, max(1, grid.size_y - 4))
    inner[:, 1 : top + 1] = ids["soil"]
    free = np.ones((inner.shape[0], inner.shape[2]), dtype=bool)
    if top > _DEPTH:
        holes = _dig_holes(draw, free.shape)
        padded = np.pad(holes, 1)
        shifts = [np.roll(padded, (dx, dz), axis=(0, 1)) for dx in (-1, 0, 1) for dz in (-1, 0, 1)]
        free = ~np.logical_or.reduce(shifts)[1:-1, 1:-1]
        bottom = top - _DEPTH + 1
        for y in range(1, top + 1):
            inner[:, y][~free] = ids["rock"]
            if y >= bottom:
                inner[:, y][holes] = ids["water"] if y == bottom else ids["air"]
    _scatter_food(draw, inner[:, top + 1], free, ids)
    material = add_extra_food(material, chem, seed, extra_food_density)
    cells = generate_world(grid, chem, seed, material=material).cells
    return _stagger_ages(hydrate_cells(cells, chem, steps=0, ground_saturation=_MOISTURE, seed=int(seed)), chem, seed)


def _stagger_ages(cells: Cells, chem: Chemistry, seed: int) -> Cells:
    """Start plants at different ages, so they do not all die in the same step."""
    key = rng.fold_in(rng.key(int(seed), device=cells.material.device), _AGE_STREAM)
    limits = (chem.max_age[cells.material.long()].float() * _MAX_AGE_SHARE).floor().clamp_min(0)
    return cells.replace(age=(rng.uniform(key, cells.material.shape) * limits).to(torch.uint8))
