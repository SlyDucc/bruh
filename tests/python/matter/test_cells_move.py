"""Tests for cells, the move pass, and the step runner (ADR 0012, slice 2).

Exact cases run one move pass at phase 0 on an 8x8x8 grid. The
placements sit in block (1, 1, 1), covering coordinates 2 and 3 on
each axis, so the swapped pairs are interior cells. On a 4x4x4 grid
at phase 0 every interior cell instead pairs with a shell cell, so
no interior swap could run there. Keys are fixed; the sideways key
was picked by an offline probe for a draw below the water spread
chance. Random cases use a fixed numpy seed and few ticks.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, block_offset, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.step import run_ticks

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
KEY_VERTICAL = 0
KEY_SIDEWAYS = 2


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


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
    chem: Chemistry, size: int, placements: dict[tuple[int, int, int], str], seed: int
) -> tuple[Cells, Cells]:
    """Run one move pass at phase 0 with a fixed key seed."""
    cells = _cells_with(chem, size, placements)
    return cells, move_pass(cells, chem, jax.random.PRNGKey(seed), 0)


def test_config_rejects_odd_and_small_dims() -> None:
    """Config asserts every size is even and at least 4."""
    with pytest.raises(AssertionError):
        Config(5, 4, 4)
    with pytest.raises(AssertionError):
        Config(4, 3, 4)
    with pytest.raises(AssertionError):
        Config(4, 4, 7)
    with pytest.raises(AssertionError):
        Config(2, 4, 4)


def test_block_offset_bits() -> None:
    """Block offset bits map phase to x, y, and z offsets in order."""
    assert block_offset(0) == (0, 0, 0)
    assert block_offset(1) == (1, 0, 0)
    assert block_offset(2) == (0, 1, 0)
    assert block_offset(4) == (0, 0, 1)
    assert block_offset(7) == (1, 1, 1)
    assert block_offset(8) == (0, 0, 0)


def test_initial_cells_shell_shapes_and_dtypes(chem: Chemistry) -> None:
    """Initial cells have a bedrock shell, air interior, and exact fields."""
    cells = initial_cells(Config(4, 4, 4), chem)
    bedrock = _name_id(chem, "bedrock")
    air = _name_id(chem, "air")
    material = np.array(cells.material)
    shell = _shell_mask(4)
    assert cells.material.shape == (4, 4, 4)
    assert cells.material.dtype == jnp.uint8
    assert np.all(material[shell] == bedrock)
    assert np.all(material[~shell] == air)
    assert float(cells.temp[0, 0, 0]) == float(chem.start_temp[bedrock])
    assert float(cells.temp[1, 1, 1]) == float(chem.start_temp[air])
    assert cells.temp.shape == (4, 4, 4) and cells.temp.dtype == jnp.bfloat16
    assert cells.charge.shape == (4, 4, 4) and cells.charge.dtype == jnp.int8
    assert cells.burn.shape == (4, 4, 4) and cells.burn.dtype == jnp.uint8
    assert cells.age.shape == (4, 4, 4) and cells.age.dtype == jnp.uint8
    assert cells.light.shape == (4, 4, 4) and cells.light.dtype == jnp.bfloat16
    assert cells.odor.shape == (2, 2, 2) and cells.odor.dtype == jnp.bfloat16
    assert cells.sound.shape == (2, 2, 2) and cells.sound.dtype == jnp.bfloat16
    for field in (cells.charge, cells.burn, cells.age, cells.light, cells.odor, cells.sound):
        assert np.all(np.array(field) == 0)


def test_sand_falls_over_air(chem: Chemistry) -> None:
    """Sand over air exchanges downward, and other fields stay in place."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "sand"})
    temp = np.array(cells.temp)
    temp[3, 3, 3] = np.float32(99.0)
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    out = move_pass(cells, chem, jax.random.PRNGKey(KEY_VERTICAL), 0)
    assert out is not cells
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "sand"}))
    np.testing.assert_array_equal(np.array(out.temp), np.array(cells.temp))


def test_water_falls_over_air(chem: Chemistry) -> None:
    """Water over air exchanges downward in one phase 0 move pass."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "water"}, KEY_VERTICAL)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "water"}))


def test_steam_rises_under_water(chem: Chemistry) -> None:
    """Steam under water exchanges upward because water is denser."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "steam", (3, 3, 3): "water"}, KEY_VERTICAL)
    expected = _expected_material(chem, 8, {(3, 3, 3): "steam", (3, 2, 3): "water"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_rock_stays_over_air(chem: Chemistry) -> None:
    """A solid rock over air does not move."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "rock"}, KEY_VERTICAL)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "rock"}))


def test_powder_diagonal_slide_when_supported(chem: Chemistry) -> None:
    """Supported sand slides diagonally down into the first open target."""
    _, out = _run_move(chem, 8, {(3, 3, 3): "sand", (3, 2, 3): "rock"}, KEY_VERTICAL)
    expected = _expected_material(chem, 8, {(2, 2, 3): "sand", (3, 2, 3): "rock"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_liquid_sideways_spread(chem: Chemistry) -> None:
    """Water beside air spreads sideways into its x partner with the fixed key."""
    _, out = _run_move(chem, 8, {(3, 2, 3): "water"}, KEY_SIDEWAYS)
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 2, 3): "water"}))


def _random_cells(chem: Chemistry) -> Cells:
    """Return an 8x8x8 grid with a seeded random interior and bedrock shell."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    names = ("air", "sand", "water", "steam", "rock", "oil", "soil")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    rng = np.random.default_rng(7)
    material[1:-1, 1:-1, 1:-1] = rng.choice(ids, size=(6, 6, 6))
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def test_conservation_over_eight_ticks(chem: Chemistry) -> None:
    """Eight ticks through the step loop keep each material count exact."""
    cells = _random_cells(chem)
    before = np.bincount(np.array(cells.material).ravel(), minlength=len(chem.names))
    out = run_ticks(cells, chem, jax.random.PRNGKey(0), 0, 8)
    after = np.bincount(np.array(out.material).ravel(), minlength=len(chem.names))
    np.testing.assert_array_equal(after, before)


def test_determinism_and_shell_intact(chem: Chemistry) -> None:
    """The same key gives the same materials bit for bit, and the shell holds."""
    cells = _random_cells(chem)
    key = jax.random.PRNGKey(0)
    first = run_ticks(cells, chem, key, 0, 8)
    second = run_ticks(cells, chem, key, 0, 8)
    np.testing.assert_array_equal(np.array(first.material), np.array(second.material))
    shell = _shell_mask(8)
    bedrock = _name_id(chem, "bedrock")
    assert np.all(np.array(first.material)[shell] == bedrock)
