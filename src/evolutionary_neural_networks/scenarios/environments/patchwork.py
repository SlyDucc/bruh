"""Extended worlds: one large grid tiled into seeded regions, each region built by a different biome."""

from __future__ import annotations

from typing import NamedTuple

from evolutionary_neural_networks.sim_adapter import generation
from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry

from .biomes import BIOMES, build_environment_cells

__all__ = [
    "MIN_REGION_SIDE",
    "REGION_SIDE",
    "Region",
    "build_patchwork_cells",
    "patchwork_plan",
    "region_biome_names",
    "region_bounds",
]

REGION_SIDE = generation.default_region_side()
MIN_REGION_SIDE = 8


class Region(NamedTuple):
    """One region of a patchwork world: its interior spans, its biome, and its own seed."""

    span_x: tuple[int, int]
    span_z: tuple[int, int]
    biome: str
    seed: int


def region_bounds(size: int, side: int = REGION_SIDE) -> list[tuple[int, int]]:
    """Return the interior spans of Sim's region grid."""
    return generation.region_bounds(size, side)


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
    """Return the regions drawn by Sim for a seeded patchwork."""
    return [Region(*region) for region in generation.patchwork_plan(grid, seed, biomes, side)]


def build_patchwork_cells(
    grid: Config, chem: Chemistry, seed: int, biomes: tuple[str, ...] | None = None, side: int = REGION_SIDE
) -> Cells:
    """Build the tiled world with each region's initial cell state."""
    return build_environment_cells("patchwork", grid, chem, seed, region_biomes=biomes, region_side=side)
