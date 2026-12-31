"""Named environment types and the per-seed choice of one type from a mix (ADR 0024)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import default_environment

from .biomes import ENVIRONMENTS, build_environment_cells
from .patchwork import REGION_SIDE, region_biome_names

__all__ = [
    "DEFAULT_ENVIRONMENT",
    "ENVIRONMENTS",
    "EnvironmentMix",
    "build_environment_cells",
    "environment_for_seed",
    "parse_mix",
]

DEFAULT_ENVIRONMENT = default_environment()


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


@dataclass(frozen=True)
class EnvironmentMix:
    """The worlds of one run: the types that seeds cycle through, patchwork settings, and optional extra food."""

    names: tuple[str, ...] = (DEFAULT_ENVIRONMENT,)
    region_side: int = REGION_SIDE
    region_biomes: tuple[str, ...] | None = None
    extra_food_density: float = 0.0
    subsoil_saturation: float | None = None
    subsoil_width: int | None = None

    @classmethod
    def from_options(
        cls,
        environment: str,
        region_side: int = REGION_SIDE,
        region_biomes: str = "",
        extra_food_density: float = 0.0,
        *,
        subsoil_saturation: float | None = None,
        subsoil_width: int | None = None,
    ) -> EnvironmentMix:
        """Build a checked mix from the Stage 1 flag values; raise `ValueError` on a bad name, side, or density."""
        density = float(extra_food_density)
        if not math.isfinite(density) or density < 0.0:
            raise ValueError(f"extra_food_density must be finite and 0 or more, got {extra_food_density}")
        biomes = tuple(part.strip() for part in region_biomes.split(",") if part.strip()) or None
        region_biome_names(biomes, int(region_side))
        return cls(parse_mix(environment), int(region_side), biomes, density, subsoil_saturation, subsoil_width)

    def build(self, grid: Config, chem: Chemistry, seed: int) -> Cells:
        """Build world `seed`: its type comes from `environment_for_seed`, with optional extra dry-ground food."""
        name = environment_for_seed(self.names, seed)
        return build_environment_cells(
            name,
            grid,
            chem,
            seed,
            region_side=self.region_side,
            region_biomes=self.region_biomes,
            extra_food_density=self.extra_food_density,
            subsoil_saturation=self.subsoil_saturation,
            subsoil_width=self.subsoil_width,
        )
