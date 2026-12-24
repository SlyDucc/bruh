"""Environment types for the material world: seeded biomes and extended patchwork worlds (ADR 0024)."""

from .ecosystem import build_ecosystem_cells, material_id
from .extra_food import EXTRA_FOODS, FOOD_SEED_SALT, add_extra_food
from .patchwork import REGION_SIDE, Region, build_patchwork_cells, patchwork_plan, region_bounds
from .registry import (
    DEFAULT_ENVIRONMENT,
    ENVIRONMENTS,
    EnvironmentMix,
    build_environment_cells,
    environment_for_seed,
    parse_mix,
)
from .spawn import SPAWN_LAYOUTS, cluster_spawns, safe_spawn_cells, safe_spawn_spots, spread_spawns

__all__ = [
    "DEFAULT_ENVIRONMENT",
    "ENVIRONMENTS",
    "EXTRA_FOODS",
    "FOOD_SEED_SALT",
    "REGION_SIDE",
    "SPAWN_LAYOUTS",
    "EnvironmentMix",
    "Region",
    "add_extra_food",
    "build_ecosystem_cells",
    "build_environment_cells",
    "build_patchwork_cells",
    "cluster_spawns",
    "environment_for_seed",
    "material_id",
    "parse_mix",
    "patchwork_plan",
    "region_bounds",
    "safe_spawn_cells",
    "safe_spawn_spots",
    "spread_spawns",
]
