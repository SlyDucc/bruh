"""Extended worlds: one large grid tiled into seeded regions, each region built by a different biome."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry

from .biomes import BIOMES
from .canvas import Canvas

__all__ = [
    "MIN_REGION_SIDE",
    "REGION_SIDE",
    "Region",
    "build_patchwork_cells",
    "patchwork_plan",
    "region_biome_names",
    "region_bounds",
]

REGION_SIDE = 16  # target interior cells per region side; the default Stage 1 grid of 32 gives 2 by 2 regions
# The ecosystem biome needs a region grid of 8 or more (tests/python/scenarios/environments/test_environments.py).
MIN_REGION_SIDE = 8


class Region(NamedTuple):
    """One region of a patchwork world: its interior spans, its biome, and its own seed."""

    span_x: tuple[int, int]
    span_z: tuple[int, int]
    biome: str
    seed: int


def region_bounds(size: int, side: int = REGION_SIDE) -> list[tuple[int, int]]:
    """Split the interior `[1, size - 1)` into near-equal spans of even width, one span per region.

    Even widths keep every region grid even, as `Config` requires.
    """
    pairs = (size - 2) // 2
    count = max(1, round((size - 2) / side))
    cuts = [1 + 2 * (pairs * i // count) for i in range(count + 1)]
    return list(zip(cuts[:-1], cuts[1:], strict=True))


def region_biome_names(biomes: tuple[str, ...] | None, side: int) -> tuple[str, ...]:
    """Return the checked biome names for a patchwork world; raise `ValueError` on a bad name or region side."""
    names = tuple(sorted(BIOMES)) if biomes is None else tuple(biomes)
    unknown = sorted(set(names) - set(BIOMES))
    if unknown or not names:
        raise ValueError(f"unknown or empty region biomes {unknown}; choices: {', '.join(sorted(BIOMES))}")
    if side < MIN_REGION_SIDE:
        raise ValueError(f"region side must be {MIN_REGION_SIDE} or more, got {side}")
    return names


def patchwork_plan(
    grid: Config, seed: int, biomes: tuple[str, ...] | None = None, side: int = REGION_SIDE
) -> list[Region]:
    """Draw the region layout of one patchwork world from `seed`, row by row along x.

    Region biomes come from `biomes` (default: every biome in name order); regions are about `side` cells wide.
    """
    names = region_biome_names(biomes, side)
    rng = np.random.default_rng(int(seed))
    return [
        Region(span_x, span_z, names[int(rng.integers(len(names)))], int(rng.integers(2**31)))
        for span_x in region_bounds(grid.size_x, side)
        for span_z in region_bounds(grid.size_z, side)
    ]


def build_patchwork_cells(
    grid: Config, chem: Chemistry, seed: int, biomes: tuple[str, ...] | None = None, side: int = REGION_SIDE
) -> Cells:
    """Build one extended world of biome regions laid out by `patchwork_plan`.

    Each region is built on a grid of its own size, then its interior is pasted in. Ground heights do not match
    across a region border, so a border can be a ledge that a body must climb, dig, or build past.
    Soil moisture and plant ages come with each region.
    """
    canvas = Canvas.blank(grid, chem)
    pasted = {"material": canvas.material, "burn": canvas.burn}
    pasted.update({name: np.array(getattr(canvas.base, name)) for name in ("moisture", "age")})
    for region in patchwork_plan(grid, seed, biomes, side):
        (x0, x1), (z0, z1) = region.span_x, region.span_z
        sub = Config(x1 - x0 + 2, grid.size_y, z1 - z0 + 2, grid.cell_size_m, grid.tick_s)
        cells = BIOMES[region.biome](sub, chem, region.seed)
        for name, field in pasted.items():
            field[x0:x1, :, z0:z1] = np.asarray(getattr(cells, name))[1:-1, :, 1:-1]
    return canvas.cells().replace(moisture=jnp.asarray(pasted["moisture"]), age=jnp.asarray(pasted["age"]))
