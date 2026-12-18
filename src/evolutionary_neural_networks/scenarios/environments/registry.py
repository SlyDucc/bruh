"""Named environment types and the per-seed choice of one type from a mix (ADR 0024)."""

from __future__ import annotations

from dataclasses import dataclass

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry

from .biomes import BIOMES, CURRICULUM_ENVIRONMENTS, BiomeBuilder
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
    """The worlds of one run: the types that seeds cycle through, and the patchwork region settings."""

    names: tuple[str, ...] = (DEFAULT_ENVIRONMENT,)
    region_side: int = REGION_SIDE
    region_biomes: tuple[str, ...] | None = None

    @classmethod
    def from_options(cls, environment: str, region_side: int = REGION_SIDE, region_biomes: str = "") -> EnvironmentMix:
        """Build a checked mix from the Stage 1 flag values; raise `ValueError` on a bad name or side."""
        biomes = tuple(part.strip() for part in region_biomes.split(",") if part.strip()) or None
        region_biome_names(biomes, int(region_side))
        return cls(parse_mix(environment), int(region_side), biomes)

    def build(self, grid: Config, chem: Chemistry, seed: int) -> Cells:
        """Build world `seed`: its type comes from `environment_for_seed`."""
        name = environment_for_seed(self.names, seed)
        if name == PATCHWORK:
            return build_patchwork_cells(grid, chem, seed, self.region_biomes, self.region_side)
        return build_environment_cells(name, grid, chem, seed)
