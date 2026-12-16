"""Seeded biome builders: each turns `(grid, chem, seed)` into one world of a distinct environment type."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.scenarios.tasks.ecosystem import build_ecosystem_cells

from .canvas import Canvas, smooth_heights

__all__ = ["BIOMES", "BiomeBuilder"]

BiomeBuilder = Callable[[Config, Chemistry, int], Cells]


def _count(canvas: Canvas, density: float, lo: int, hi: int) -> int:
    """Scale a feature count with the interior area, clipped to `[lo, hi]`."""
    return int(np.clip(round(canvas.area() * density), lo, hi))


def _blob(canvas: Canvas, rng: np.random.Generator, radius: int) -> np.ndarray:
    """Return an `(X, Z)` ellipse mask of about `radius` at a seeded interior center."""
    g = canvas.grid
    rx = max(1, min(radius, (g.size_x - 4) // 2))
    rz = max(1, min(radius, (g.size_z - 4) // 2))
    cx = int(rng.integers(1 + rx, g.size_x - 1 - rx)) if g.size_x - 2 > 2 * rx else g.size_x // 2
    cz = int(rng.integers(1 + rz, g.size_z - 1 - rz)) if g.size_z - 2 > 2 * rz else g.size_z // 2
    xs, zs = np.meshgrid(np.arange(g.size_x), np.arange(g.size_z), indexing="ij")
    mask = ((xs - cx) / rx) ** 2 + ((zs - cz) / rz) ** 2 <= 1.0
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    return mask


def _span(grid: Config) -> int:
    return min(grid.size_x, grid.size_z)


def build_wetland_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Low flat ground with many shallow ponds, clay banks, and dense plants at the water's edge."""
    rng = np.random.default_rng(int(seed))
    canvas = Canvas.blank(grid, chem)
    canvas.lay_ground(smooth_heights(rng, grid, 2, min(4, grid.size_y - 4), 3))
    wet = np.zeros_like(canvas.wet)
    for _ in range(_count(canvas, 1 / 60, 2, 6)):
        wet |= _blob(canvas, rng, int(rng.integers(1, max(2, _span(grid) // 8) + 1)))
    canvas.flood([(x, z) for x, z in canvas.columns() if wet[x, z]], depth=int(rng.integers(1, 3)), floor="clay")
    for x, z in canvas.near(canvas.dry_columns(), canvas.wet, 1):
        if rng.random() < 0.4:
            canvas.material[x, int(canvas.top[x, z]), z] = canvas.id("clay")
    banks = canvas.near(canvas.dry_columns(), canvas.wet, 2)
    for col in [banks[int(i)] for i in rng.permutation(len(banks))[: _count(canvas, 0.04, 3, 30)]]:
        canvas.stack(col, "plant", int(rng.integers(1, 3)))
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), canvas.wet, 3), "seed", _count(canvas, 0.02, 2, 16))
    canvas.scatter(rng, canvas.dry_columns(), "fruit", _count(canvas, 0.01, 1, 8))
    return canvas.cells()


def build_arid_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Sand dunes and rock outcrops with food clustered at one small oasis."""
    rng = np.random.default_rng(int(seed))
    canvas = Canvas.blank(grid, chem)
    canvas.lay_ground(smooth_heights(rng, grid, 2, min(5, grid.size_y - 4), 4), surface="sand", depth=2)
    oasis = _blob(canvas, rng, max(1, _span(grid) // 10))
    for x, z in canvas.near(canvas.columns(), oasis, 2):
        canvas.material[x, int(canvas.top[x, z]), z] = canvas.id("soil")
    canvas.flood([(x, z) for x, z in canvas.columns() if oasis[x, z]], depth=2, floor="clay")
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), oasis, 2), "plant", _count(canvas, 0.015, 2, 8))
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), oasis, 3), "fruit", _count(canvas, 0.008, 1, 5))
    canvas.scatter(rng, canvas.dry_columns(), "rock", _count(canvas, 0.04, 1, 40), height=2)
    canvas.scatter(rng, canvas.dry_columns(), "seed", _count(canvas, 0.006, 1, 6))
    return canvas.cells()


def build_forest_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Rolling soil under dense wood trunks, with undergrowth and fruit in the shade and one small pond."""
    rng = np.random.default_rng(int(seed))
    canvas = Canvas.blank(grid, chem)
    canvas.lay_ground(smooth_heights(rng, grid, 2, min(5, grid.size_y - 4), 3))
    pond = _blob(canvas, rng, max(1, _span(grid) // 12))
    canvas.flood([(x, z) for x, z in canvas.columns() if pond[x, z]], depth=1)
    free = canvas.dry_columns()
    for index in rng.permutation(len(free))[: _count(canvas, 0.05, 3, 48)]:
        canvas.stack(free[int(index)], "wood", int(rng.integers(2, 5)))
    trunks = np.zeros_like(canvas.wet)
    for x, z in canvas.taken:
        trunks[x, z] = True
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), trunks, 1), "plant", _count(canvas, 0.03, 2, 24))
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), trunks, 2), "fruit", _count(canvas, 0.02, 2, 16))
    canvas.scatter(rng, canvas.dry_columns(), "seed", _count(canvas, 0.01, 1, 8))
    return canvas.cells()


def build_highlands_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Steep rock terraces under thin soil, a lake in the lowest basin, and food on the high ground."""
    rng = np.random.default_rng(int(seed))
    canvas = Canvas.blank(grid, chem)
    heights = smooth_heights(rng, grid, 2, max(2, grid.size_y - 4), 4)
    canvas.lay_ground(heights, surface="soil", under="rock")
    interior = canvas.top[1:-1, 1:-1]
    low, high = int(interior.min()), int(np.quantile(interior, 0.6))
    lake = [(x, z) for x, z in canvas.columns() if canvas.top[x, z] == low]
    if len(lake) <= canvas.area() // 4:
        canvas.flood(lake, depth=1)
    upland = [(x, z) for x, z in canvas.dry_columns() if canvas.top[x, z] >= high]
    canvas.scatter(rng, upland, "plant", _count(canvas, 0.02, 2, 16), height=2)
    canvas.scatter(rng, upland, "fruit", _count(canvas, 0.015, 2, 12))
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), canvas.wet, 2), "seed", _count(canvas, 0.01, 1, 8))
    return canvas.cells()


BIOMES: dict[str, BiomeBuilder] = {
    "ecosystem": build_ecosystem_cells,
    "wetland": build_wetland_cells,
    "arid": build_arid_cells,
    "forest": build_forest_cells,
    "highlands": build_highlands_cells,
}
