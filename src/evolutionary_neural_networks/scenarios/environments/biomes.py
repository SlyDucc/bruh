"""Seeded biome builders: each turns `(grid, chem, seed)` into one world of a distinct environment type."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from evolutionary_neural_networks.matter.biology.life import stagger_ages
from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.physics.moisture import hydrate_cells
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells

from .canvas import Canvas, smooth_heights

__all__ = ["BIOMES", "CURRICULUM_ENVIRONMENTS", "BiomeBuilder"]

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


def _finish(canvas: Canvas, chem: Chemistry, seed: int, *, steps: int, saturation: float) -> Cells:
    """Hydrate ground moisture and stagger initial aging-cell ages to prevent synchronized waves."""
    hydrated = hydrate_cells(canvas.cells(), chem, steps=steps, ground_saturation=saturation, seed=int(seed))
    return stagger_ages(hydrated, chem, int(seed))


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
    return _finish(canvas, chem, seed, steps=12, saturation=0.40)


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
    return _finish(canvas, chem, seed, steps=12, saturation=0.0)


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
    return _finish(canvas, chem, seed, steps=12, saturation=0.32)


def build_highlands_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Steep rock terraces under thin soil, a level lake in the low ground, and food on the high ground."""
    rng = np.random.default_rng(int(seed))
    canvas = Canvas.blank(grid, chem)
    heights = smooth_heights(rng, grid, 2, max(2, grid.size_y - 4), 4)
    canvas.lay_ground(heights, surface="soil", under="rock")
    interior = canvas.top[1:-1, 1:-1]
    high = int(np.quantile(interior, 0.6))
    level = max(2, int(np.quantile(interior, 0.12)))
    if (interior <= level).mean() <= 0.3:
        canvas.fill_basin(level)
    upland = [(x, z) for x, z in canvas.dry_columns() if canvas.top[x, z] >= high]
    canvas.scatter(rng, upland, "plant", _count(canvas, 0.02, 2, 16), height=2)
    canvas.scatter(rng, upland, "fruit", _count(canvas, 0.015, 2, 12))
    canvas.scatter(rng, canvas.near(canvas.dry_columns(), canvas.wet, 2), "seed", _count(canvas, 0.01, 1, 8))
    return _finish(canvas, chem, seed, steps=12, saturation=0.38)


def _flat_soil_canvas(grid: Config, chem: Chemistry) -> Canvas:
    """Build a level two-row soil floor at `y = 1..2` with unobstructed eye-level sightlines."""
    canvas = Canvas.blank(grid, chem)
    heights = np.full((grid.size_x, grid.size_z), 2, dtype=np.int32)
    canvas.lay_ground(heights, surface="soil", under="soil", depth=2)
    return canvas


def _scatter_equal(canvas: Canvas, rng: np.random.Generator, materials: tuple[str, ...], total: int) -> None:
    per_mat, rem = divmod(total, len(materials))
    for index, name in enumerate(materials):
        count = per_mat + (1 if index < rem else 0)
        if count > 0:
            canvas.scatter(rng, canvas.dry_columns(), name, count)


def build_flat_forage_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Flat soil arena with balanced ecosystem foods (`plant`, `fruit`, `seed`), capped at 48 cells (ADR 0003)."""
    rng = np.random.default_rng(int(seed))
    canvas = _flat_soil_canvas(grid, chem)
    usable = max(0, canvas.area() - 1)
    total_food = min(_count(canvas, 0.04, 3, 48), usable)
    _scatter_equal(canvas, rng, ("plant", "fruit", "seed"), total_food)
    return _finish(canvas, chem, seed, steps=0, saturation=0.45)


def build_flat_distractors_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Flat soil arena with balanced foods (cap 48) plus 3x non-edible distractors (`sand`, `rock`, `wood`, cap 144)."""
    rng = np.random.default_rng(int(seed))
    canvas = _flat_soil_canvas(grid, chem)
    usable = max(0, canvas.area() - 1)
    total_food = min(_count(canvas, 0.04, 3, 48), max(1, usable // 4) if usable else 0)
    total_dist = min(_count(canvas, 0.12, 3, 144), max(0, usable - total_food))
    _scatter_equal(canvas, rng, ("plant", "fruit", "seed"), total_food)
    _scatter_equal(canvas, rng, ("sand", "rock", "wood"), total_dist)
    return _finish(canvas, chem, seed, steps=0, saturation=0.45)


def _sinkholes(canvas: Canvas, rng: np.random.Generator, share: float) -> np.ndarray:
    """Return an `(X, Z)` mask of 2 by 2 holes on about `share` of the area, three or more cells apart.

    Holes also touch the outer walls. Otherwise the outer columns are a safe lane that an agent can circle blindly.
    """
    size, gap = 2, 3
    holes = np.zeros_like(canvas.wet)
    end_x, end_z = canvas.grid.size_x - 1, canvas.grid.size_z - 1
    corners = [(x, z) for x, z in canvas.columns() if x + size <= end_x and z + size <= end_z]
    left = _count(canvas, share / size**2, 1, canvas.area())
    for index in rng.permutation(len(corners)):
        x, z = corners[int(index)]
        if left == 0:
            break
        if not holes[max(0, x - gap) : x + size + gap, max(0, z - gap) : z + size + gap].any():
            holes[x : x + size, z : z + size] = True
            left -= 1
    return holes


def build_sinkhole_cells(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Level soil with scattered food and rock sinkholes that hold an agent that walks in without looking.

    A body climbs one cell and cannot dig rock, so it starves in a hole that is three cells deep.
    The water at the bottom keeps spawn cells out of the holes.
    """
    rng = np.random.default_rng(int(seed))
    canvas = Canvas.blank(grid, chem)
    top, depth = min(4, max(1, grid.size_y - 4)), 3
    canvas.lay_ground(np.full((grid.size_x, grid.size_z), top))
    if top > depth:
        holes = _sinkholes(canvas, rng, 0.06)
        for x, z in canvas.near(canvas.columns(), holes, 1):
            canvas.material[x, 1 : top + 1, z] = canvas.id("rock")
            canvas.taken.add((x, z))
        canvas.material[:, top - depth + 1 : top + 1][holes[:, None].repeat(depth, axis=1)] = canvas.id("air")
        canvas.material[:, top - depth + 1][holes] = canvas.id("water")
        canvas.wet |= holes
    _scatter_equal(canvas, rng, ("plant", "fruit", "seed"), _count(canvas, 0.03, 3, canvas.area()))
    return _finish(canvas, chem, seed, steps=0, saturation=0.45)


BIOMES: dict[str, BiomeBuilder] = {
    "ecosystem": build_ecosystem_cells,
    "wetland": build_wetland_cells,
    "arid": build_arid_cells,
    "forest": build_forest_cells,
    "highlands": build_highlands_cells,
}

CURRICULUM_ENVIRONMENTS: dict[str, BiomeBuilder] = {
    "flat_forage": build_flat_forage_cells,
    "flat_distractors": build_flat_distractors_cells,
    "sinkholes": build_sinkhole_cells,
}
