"""Expose Sim's named environments, the sinkhole world built here, and the subset available to patchwork regions."""

from collections.abc import Callable
from functools import partial

from evolutionary_neural_networks.sim_adapter.cells import Cells, Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.generation import biome_names, environment_names, generate_world

from .sinkholes import build_sinkhole_cells

SINKHOLES = "sinkholes"
BiomeBuilder = Callable[[Config, Chemistry, int], Cells]


def build_environment_cells(
    name: str,
    grid: Config,
    chem: Chemistry,
    seed: int,
    *,
    region_side: int | None = None,
    region_biomes: tuple[str, ...] | None = None,
    extra_food_density: float = 0.0,
) -> Cells:
    """Build one seeded world from the environments available to Stage 1."""
    if name not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {name!r}; choices: {', '.join(sorted(ENVIRONMENTS))}")
    if name == SINKHOLES:
        return build_sinkhole_cells(grid, chem, seed, extra_food_density)
    return generate_world(
        grid,
        chem,
        seed,
        preset=name,
        region_side=region_side,
        region_biomes=region_biomes,
        extra_food_density=extra_food_density,
    ).cells


ENVIRONMENTS: dict[str, BiomeBuilder] = {
    name: partial(build_environment_cells, name) for name in (*environment_names(), SINKHOLES)
}
BIOMES = {name: ENVIRONMENTS[name] for name in biome_names()}
