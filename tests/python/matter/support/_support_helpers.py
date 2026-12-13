"""Shared builders for the support pass test modules."""

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry


def _cells(chem: Chemistry, placements: dict, size: tuple[int, int, int] = (12, 10, 12)) -> Cells:
    """Return initial cells on the given grid (default 12 by 10 by 12) with named materials placed."""
    cells = initial_cells(Config(*size), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _support(cells: Cells, run) -> Cells:
    """Run one support pass through the given jitted runner at key 0, phase 0."""
    return run(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))


def _mat(cells: Cells, chem: Chemistry, coord) -> str:
    """Return the material name at one cell."""
    return chem.names[int(cells.material[coord])]


def _pillar(x: int, z: int, name: str, top: int = 3) -> dict:
    """Return placements for a pillar standing on the bedrock floor."""
    return {(x, y, z): name for y in range(1, top + 1)}


def _coords_of(cells: Cells, chem: Chemistry, name: str) -> set:
    """Return the set of (x, y, z) coordinates holding material `name`."""
    coords = np.argwhere(np.asarray(cells.material) == chem.names.index(name))
    return {tuple(int(v) for v in coord) for coord in coords}
