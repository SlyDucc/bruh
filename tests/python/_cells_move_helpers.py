"""Shared builders for the cells and move-pass test modules."""

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.physics.move import move_pass

KEY_VERTICAL = 0
KEY_SIDEWAYS = 2
KEY_SMOKE_SIDEWAYS = 2
KEY_STEAM_SIDEWAYS = 3


def _name_id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells_with(chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str]) -> Cells:
    """Return initial cells of one cubic size with named materials placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _expected_material(chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str]) -> np.ndarray:
    """Return the expected material array: shell, air interior, placements."""
    cells = _cells_with(chem, size, placements)
    return np.array(cells.material)


def _shell_mask(size: int) -> np.ndarray:
    """Return where a cubic grid of one size is on its outer shell."""
    index = np.arange(size)
    shell_x = (index == 0) | (index == size - 1)
    mask = np.zeros((size, size, size), dtype=bool)
    mask[shell_x, :, :] = True
    mask[:, shell_x, :] = True
    mask[:, :, shell_x] = True
    return mask


def _run_move(
    chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str], seed: int, runner=None
) -> tuple[Cells, Cells]:
    """Run one move pass at phase 0 with a fixed key seed, via `runner` when given."""
    cells = _cells_with(chem, size, placements)
    key = jax.random.PRNGKey(seed)
    if runner is None:
        return cells, move_pass(cells, chem, key, 0)
    return cells, runner(cells, key, jnp.asarray(0, jnp.int32))


def _random_cells(chem: Chemistry) -> Cells:
    """Return an 8x8x8 grid with a seeded random interior and bedrock shell."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    names = ("air", "sand", "water", "steam", "rock", "oil", "soil")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    rng = np.random.default_rng(7)
    material[1:-1, 1:-1, 1:-1] = rng.choice(ids, size=(6, 6, 6))
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _cells_with_fields(
    chem: Chemistry,
    size: int,
    placements: dict[tuple[int, int, int], str],
    temps: dict[tuple[int, int, int], float] | None = None,
    burns: dict[tuple[int, int, int], int] | None = None,
) -> Cells:
    """Return cells with named materials plus exact temp and burn placements."""
    cells = _cells_with(chem, size, placements)
    if temps:
        temp = np.array(cells.temp)
        for coord, value in temps.items():
            temp[coord] = np.float32(value)
        cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    if burns:
        burn = np.array(cells.burn)
        for coord, value in burns.items():
            burn[coord] = value
        cells = cells.replace(burn=jnp.asarray(burn, dtype=jnp.uint8))
    return cells


def _random_field_cells(chem: Chemistry) -> Cells:
    """Return the seeded random grid with random temp, charge, burn, and age."""
    cells = _random_cells(chem)
    rng = np.random.default_rng(11)
    shape = (8, 8, 8)
    return cells.replace(
        temp=jnp.asarray(rng.integers(-50, 300, size=shape), dtype=jnp.bfloat16),
        charge=jnp.asarray(rng.integers(-3, 4, size=shape), dtype=jnp.int8),
        burn=jnp.asarray(rng.integers(0, 6, size=shape), dtype=jnp.uint8),
        age=jnp.asarray(rng.integers(0, 10, size=shape), dtype=jnp.uint8),
    )


def _distinct_field_cells(chem: Chemistry) -> Cells:
    """Return an 8x8x8 grid with random materials and distinct field values.

    Every cell holds a different temp, charge, burn, and age value,
    so each field multiset identifies its cells exactly.
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    rng = np.random.default_rng(3)
    names = ("air", "sand", "water", "steam", "rock", "oil", "soil")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    material = rng.choice(ids, size=(8, 8, 8)).astype(np.uint8)
    index = np.arange(512, dtype=np.int32).reshape(8, 8, 8)
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(index, dtype=jnp.bfloat16),
        charge=jnp.asarray(index % 128 - 64, dtype=jnp.int8),
        burn=jnp.asarray(index % 256, dtype=jnp.uint8),
        age=jnp.asarray(index % 256, dtype=jnp.uint8),
    )


def _shell_less(chem: Chemistry, placements: dict[tuple[int, int, int], str]) -> Cells:
    """Return shell-less 8x8x8 cells: air everywhere plus the placements."""
    cells = _cells_with(chem, 8, placements)
    material = np.full((8, 8, 8), _name_id(chem, "air"), dtype=np.uint8)
    for coord, name in placements.items():
        material[coord] = _name_id(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))
