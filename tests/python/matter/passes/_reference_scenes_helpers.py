"""Seeded test scenes for the reference harness: empty, pool, fire, dam, and dense (ADR 0019)."""

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.viewer.sandbox.presets import build_empty_cells, build_fire_cycle_cells

DEFAULT_GRID = Config(16, 16, 16)


def _paint(cells: Cells, chem: Chemistry, boxes: list[tuple[tuple[slice, slice, slice], str]]) -> Cells:
    """Return `cells` with each slice box set to a named material at its start temperature."""
    material = np.array(cells.material)
    temp = np.array(cells.temp, dtype=np.float32)
    for index, name in boxes:
        mid = chem.names.index(name)
        material[index] = mid
        temp[index] = float(chem.start_temp[mid])
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8), temp=jnp.asarray(temp, dtype=jnp.float32).astype(jnp.bfloat16)
    )


def build_empty(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build the empty preset: soil floor over air."""
    return build_empty_cells(grid, chem, seed)


def build_pool(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build a still water pool, two cells deep, on the soil floor."""
    cells = build_empty_cells(grid, chem, seed)
    inner = slice(2, grid.size_x - 2), slice(3, 5), slice(2, grid.size_z - 2)
    return _paint(cells, chem, [(inner, "water")])


def build_fire(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build the burning wood pile from the fire-cycle preset."""
    return build_fire_cycle_cells(grid, chem, seed)


def build_dam(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Build a water column held by a brick wall with a two-by-two gap at the base, so water spills."""
    cells = build_empty_cells(grid, chem, seed)
    wall_x = grid.size_x // 2
    top = grid.size_y - 3
    mid_z = grid.size_z // 2
    boxes = [
        ((slice(1, wall_x), slice(3, top + 1), slice(1, grid.size_z - 1)), "water"),
        ((slice(wall_x, wall_x + 1), slice(3, top + 1), slice(1, grid.size_z - 1)), "brick"),
        ((slice(wall_x, wall_x + 1), slice(3, 5), slice(mid_z - 1, mid_z + 1)), "air"),
    ]
    return _paint(cells, chem, boxes)


def build_dense(grid: Config, chem: Chemistry, seed: int) -> Cells:
    """Fill the interior with a seeded random mix of every non-shell material, with random ages and burn counters."""
    cells = build_empty_cells(grid, chem, seed)
    rng = np.random.default_rng(seed)
    shell = chem.names.index("bedrock")
    ids = np.array([i for i in range(len(chem.names)) if i != shell], dtype=np.uint8)
    material = np.array(cells.material)
    interior = (slice(1, -1),) * 3
    shape = material[interior].shape
    material[interior] = rng.choice(ids, size=shape)
    age = np.zeros(material.shape, dtype=np.uint8)
    burn = np.zeros(material.shape, dtype=np.uint8)
    age[interior] = rng.integers(0, 100, size=shape)
    burn[interior] = rng.integers(0, 4, size=shape)
    temp = np.asarray(chem.start_temp, dtype=np.float32)[material]
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.float32).astype(jnp.bfloat16),
        age=jnp.asarray(age),
        burn=jnp.asarray(burn),
    )


SCENES: dict[str, Callable[[Config, Chemistry, int], Cells]] = {
    "empty": build_empty,
    "pool": build_pool,
    "fire": build_fire,
    "dam": build_dam,
    "dense": build_dense,
}
