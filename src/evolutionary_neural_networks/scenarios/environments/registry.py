"""Named environment types and the per-seed choice of one type from a mix (ADR 0024)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import as_numpy

from .biomes import BIOMES, CURRICULUM_ENVIRONMENTS, BiomeBuilder
from .extra_food import add_extra_food
from .patchwork import REGION_SIDE, build_patchwork_cells, region_biome_names

__all__ = [
    "DEFAULT_ENVIRONMENT",
    "ENVIRONMENTS",
    "EnvironmentMix",
    "build_environment_cells",
    "environment_for_seed",
    "parse_mix",
]

DEFAULT_ENVIRONMENT = "ecosystem"
PATCHWORK = "patchwork"

ENVIRONMENTS: dict[str, BiomeBuilder] = {**BIOMES, **CURRICULUM_ENVIRONMENTS, PATCHWORK: build_patchwork_cells}


def parse_mix(text: str) -> tuple[str, ...]:
    """Parse a comma-separated list of environment names, keeping order and repeats as weights."""
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(names) - set(ENVIRONMENTS))
    if unknown or not names:
        raise ValueError(f"unknown environments {unknown} in {text!r}; choices: {', '.join(sorted(ENVIRONMENTS))}")
    return names


def environment_for_seed(mix: tuple[str, ...], seed: int) -> str:
    """Return the environment of world `seed` in `mix`: seeds cycle through the mix in order."""
    return mix[int(seed) % len(mix)]


def build_environment_cells(name: str, grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build one seeded world of environment type `name` on `grid`."""
    if name not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {name!r}; choices: {', '.join(sorted(ENVIRONMENTS))}")
    return ENVIRONMENTS[name](grid, chem, seed)


@dataclass(frozen=True)
class EnvironmentMix:
    """The worlds of one run: the types that seeds cycle through, patchwork settings, and optional extra food."""

    names: tuple[str, ...] = (DEFAULT_ENVIRONMENT,)
    region_side: int = REGION_SIDE
    region_biomes: tuple[str, ...] | None = None
    extra_food_density: float = 0.0

    @classmethod
    def from_options(
        cls,
        environment: str,
        region_side: int = REGION_SIDE,
        region_biomes: str = "",
        extra_food_density: float = 0.0,
    ) -> EnvironmentMix:
        """Build a checked mix from the Stage 1 flag values; raise `ValueError` on a bad name, side, or density."""
        density = float(extra_food_density)
        if not math.isfinite(density) or density < 0.0:
            raise ValueError(f"extra_food_density must be finite and 0 or more, got {extra_food_density}")
        biomes = tuple(part.strip() for part in region_biomes.split(",") if part.strip()) or None
        region_biome_names(biomes, int(region_side))
        return cls(parse_mix(environment), int(region_side), biomes, density)

    def build(self, grid: Config, chem: Chemistry, seed: int) -> Cells:
        """Build world `seed`: its type comes from `environment_for_seed`, with optional extra dry-ground food."""
        name = environment_for_seed(self.names, seed)
        if name == PATCHWORK:
            cells = build_patchwork_cells(grid, chem, seed, self.region_biomes, self.region_side)
        else:
            cells = build_environment_cells(name, grid, chem, seed)
        if self.extra_food_density > 0.0:
            material = add_extra_food(as_numpy(cells.material), chem, seed, self.extra_food_density)
            cells = cells.replace(material=torch.as_tensor(material, device=cells.material.device))
        return cells
