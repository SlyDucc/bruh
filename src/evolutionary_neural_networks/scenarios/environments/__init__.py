"""Environment types for the material world: seeded biomes and extended patchwork worlds (ADR 0024)."""

from .patchwork import Region, build_patchwork_cells, patchwork_plan, region_bounds
from .registry import DEFAULT_ENVIRONMENT, ENVIRONMENTS, build_environment_cells, environment_for_seed, parse_mix

__all__ = [
    "DEFAULT_ENVIRONMENT",
    "ENVIRONMENTS",
    "Region",
    "build_environment_cells",
    "build_patchwork_cells",
    "environment_for_seed",
    "parse_mix",
    "patchwork_plan",
    "region_bounds",
]
