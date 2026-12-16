"""Named environment types and the per-seed choice of one type from a mix (ADR 0024)."""

from __future__ import annotations

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry

from .biomes import BIOMES, BiomeBuilder
from .patchwork import build_patchwork_cells

__all__ = ["DEFAULT_ENVIRONMENT", "ENVIRONMENTS", "build_environment_cells", "environment_for_seed", "parse_mix"]

DEFAULT_ENVIRONMENT = "ecosystem"

ENVIRONMENTS: dict[str, BiomeBuilder] = {**BIOMES, "patchwork": build_patchwork_cells}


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
