"""Seeded terrain canvas: heightfields and surface placement shared by the environment builders."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.scenarios.environments.ecosystem import material_id

__all__ = ["Canvas", "smooth_heights"]

Column = tuple[int, int]


def smooth_heights(rng: np.random.Generator, grid: Config, lo: int, hi: int, coarse: int) -> np.ndarray:
    """Return an `(X, Z)` integer heightfield in `[lo, hi]`, bilinear from a `coarse` by `coarse` noise grid."""
    knots = rng.uniform(lo, hi + 1, size=(coarse, coarse))
    xs = np.linspace(0, coarse - 1, grid.size_x)
    zs = np.linspace(0, coarse - 1, grid.size_z)
    x0 = np.minimum(np.floor(xs).astype(int), coarse - 2)
    z0 = np.minimum(np.floor(zs).astype(int), coarse - 2)
    fx = (xs - x0)[:, None]
    fz = (zs - z0)[None, :]
    a = knots[x0][:, z0]
    b = knots[x0 + 1][:, z0]
    c = knots[x0][:, z0 + 1]
    d = knots[x0 + 1][:, z0 + 1]
    blend = a * (1 - fx) * (1 - fz) + b * fx * (1 - fz) + c * (1 - fx) * fz + d * fx * fz
    return np.clip(np.floor(blend), lo, hi).astype(np.int64)


@dataclass
class Canvas:
    """Mutable material grid with a ground height per column.

    `top[x, z]` is the highest ground cell of a column; `wet[x, z]`
    marks columns that hold water, so later placements skip them.
    `taken` holds columns that already carry a feature.
    """

    grid: Config
    chem: Chemistry
    base: Cells
    material: np.ndarray
    burn: np.ndarray
    top: np.ndarray
    wet: np.ndarray
    taken: set[Column] = field(default_factory=set)

    @classmethod
    def blank(cls, grid: Config, chem: Chemistry) -> Canvas:
        """Return an empty canvas: the bedrock shell around air, no ground yet."""
        base = initial_cells(grid, chem)
        material = np.asarray(base.material, dtype=np.uint8).copy()
        shape = (grid.size_x, grid.size_z)
        return cls(
            grid=grid,
            chem=chem,
            base=base,
            material=material,
            burn=np.zeros(material.shape, dtype=np.uint8),
            top=np.zeros(shape, dtype=np.int64),
            wet=np.zeros(shape, dtype=bool),
        )

    def id(self, name: str) -> int:
        return material_id(self.chem, name)

    def interior(self, x: int, y: int, z: int) -> bool:
        g = self.grid
        return 1 <= x < g.size_x - 1 and 1 <= y < g.size_y - 1 and 1 <= z < g.size_z - 1

    def columns(self) -> list[Column]:
        """Return every interior `(x, z)` column in row-major order."""
        return [(x, z) for x in range(1, self.grid.size_x - 1) for z in range(1, self.grid.size_z - 1)]

    def dry_columns(self) -> list[Column]:
        """Return interior columns with no water and no feature yet."""
        return [(x, z) for x, z in self.columns() if not self.wet[x, z] and (x, z) not in self.taken]

    def area(self) -> int:
        return max(1, (self.grid.size_x - 2) * (self.grid.size_z - 2))

    def lay_ground(self, heights: np.ndarray, surface: str = "soil", under: str = "soil", depth: int = 1) -> None:
        """Fill each column up to `heights`, with `depth` cells of `surface` over `under`."""
        top_cap = self.grid.size_y - 3
        for x, z in self.columns():
            h = int(np.clip(heights[x, z], 1, top_cap))
            self.top[x, z] = h
            self.material[x, 1 : h + 1, z] = self.id(under)
            self.material[x, max(1, h - depth + 1) : h + 1, z] = self.id(surface)

    def flood(self, cols: list[Column], depth: int, floor: str | None = None) -> None:
        """Turn the top `depth` ground cells of `cols` into water, lined with `floor` when given."""
        for x, z in cols:
            h = int(self.top[x, z])
            bottom = max(1, h - depth + 1)
            if floor is not None and bottom > 1:
                self.material[x, bottom - 1, z] = self.id(floor)
            self.material[x, bottom : h + 1, z] = self.id("water")
            self.wet[x, z] = True

    def fill_basin(self, level: int) -> None:
        """Fill every column at or below `level` with water up to `level`, so the lake surface is flat."""
        for x, z in self.columns():
            if self.top[x, z] > level:
                continue
            ground = min(int(self.top[x, z]), level - 1)
            self.material[x, ground + 1 : level + 1, z] = self.id("water")
            self.top[x, z] = ground
            self.wet[x, z] = True

    def stack(self, col: Column, name: str, height: int = 1) -> int:
        """Stack `height` cells of `name` on a column's ground; return the count placed."""
        x, z = col
        placed = 0
        for y in range(int(self.top[x, z]) + 1, int(self.top[x, z]) + 1 + height):
            if not self.interior(x, y, z) or self.material[x, y, z] != self.id("air"):
                break
            self.material[x, y, z] = self.id(name)
            placed += 1
        if placed:
            self.taken.add(col)
        return placed

    def scatter(self, rng: np.random.Generator, cols: list[Column], name: str, count: int, height: int = 1) -> None:
        """Stack `name` on up to `count` seeded picks from `cols` that are still free."""
        if count <= 0 or not cols:
            return
        for index in rng.permutation(len(cols))[:count]:
            col = cols[int(index)]
            if col not in self.taken:
                self.stack(col, name, height)

    def near(self, cols: list[Column], targets: np.ndarray, reach: int) -> list[Column]:
        """Return the columns of `cols` within Chebyshev distance `reach` of a `targets` column."""
        tx, tz = np.nonzero(targets)
        if len(tx) == 0:
            return []
        return [(x, z) for x, z in cols if int(np.min(np.maximum(np.abs(tx - x), np.abs(tz - z)))) <= reach]

    def cells(self) -> Cells:
        """Return the finished `Cells` with per-material start temperatures."""
        temp = self.chem.start_temp[jnp.asarray(self.material, jnp.uint8)].astype(jnp.bfloat16)
        return self.base.replace(
            material=jnp.asarray(self.material, jnp.uint8), temp=temp, burn=jnp.asarray(self.burn, jnp.uint8)
        )
