"""The Rust heat, charge, moisture, and fields passes give the same bits as the JAX passes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import assert_same_cells, native_pass, random_cells, reference_pass

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.native import run_native_ticks

pytestmark = pytest.mark.xdist_group("native")

GRID = Config(12, 8, 16)
HEAT, CHARGE, FIELDS, MOISTURE = 3, 5, 7, 8
# The fields that each pass must change on the random scenes, so that a pass that does nothing fails.
CHANGED = {
    HEAT: ("material", "temp", "burn", "age", "moisture", "dig_progress"),
    CHARGE: ("material", "charge"),
    FIELDS: ("odor", "sound"),
    MOISTURE: ("moisture",),
}


@pytest.mark.parametrize("index", CHANGED)
def test_pass_matches_jax(index: int, chem) -> None:
    unchanged = set(CHANGED[index])
    for seed in range(6):
        cells = random_cells(chem, GRID, seed, patchy=seed % 2 == 1)
        for tick in (seed, seed + 5):
            key = jax.random.PRNGKey(seed)
            expected = reference_pass(index, cells, chem, key, tick)
            unchanged -= {name for name in unchanged if jnp.any(getattr(expected, name) != getattr(cells, name))}
            assert_same_cells(native_pass(index, cells, chem, key, tick), expected, f"seed={seed} tick={tick}")
    assert not unchanged


@pytest.mark.parametrize("index", CHANGED)
def test_layers_and_a_lone_charge_match_jax(index: int, chem) -> None:
    """Rows of one material and rows without charge take shorter paths in the Rust passes."""
    cells = random_cells(chem, GRID, 8)
    rows = np.random.default_rng(8).integers(0, len(chem.names), (GRID.size_x, GRID.size_y, 1)).astype(np.uint8)
    rows[4:9, 3] = int(chem.conducts.argmax())
    charge = jnp.zeros_like(cells.charge).at[6, 3, 7].set(100)
    inside = cells.material != chem.names.index("bedrock")
    cells = cells.replace(material=jnp.where(inside, rows, cells.material), charge=charge)
    key = jax.random.PRNGKey(3)
    assert_same_cells(native_pass(index, cells, chem, key, 2), reference_pass(index, cells, chem, key, 2))


@pytest.mark.parametrize("index", CHANGED)
@pytest.mark.parametrize("end", (0, -1))
def test_rows_that_differ_only_at_one_end_match_jax(index: int, end: int, chem) -> None:
    """A row of one material still needs a look at its first and last cell. The length is not a multiple of 8."""
    grid = Config(12, 8, 12)
    cells, key = random_cells(chem, grid, 6), jax.random.PRNGKey(4)
    calm = cells.replace(
        material=jnp.full_like(cells.material, chem.names.index("air")),
        temp=jnp.full_like(cells.temp, 20.0),
        moisture=jnp.zeros_like(cells.moisture),
    )
    names = ("material", "temp", "moisture")
    cells = calm.replace(
        **{name: getattr(calm, name).at[:, :, end].set(getattr(cells, name)[:, :, 5]) for name in names}
    )
    assert_same_cells(native_pass(index, cells, chem, key, 1), reference_pass(index, cells, chem, key, 1))


def test_moisture_of_a_row_length_that_is_no_multiple_of_8_matches_jax(chem) -> None:
    cells, key = random_cells(chem, Config(12, 8, 12), 7), jax.random.PRNGKey(6)
    assert_same_cells(native_pass(MOISTURE, cells, chem, key, 0), reference_pass(MOISTURE, cells, chem, key, 0))


@pytest.mark.parametrize("index", (HEAT, CHARGE, FIELDS))
@pytest.mark.parametrize("tick_s", (0.02, 0.5, 3.0))
def test_other_tick_lengths_match_jax(index: int, tick_s: float, chem) -> None:
    """A tick of 0.5 seconds or more reaches the stability cap of each diffusion coefficient."""
    slow = chem.replace(tick_s=jnp.float32(tick_s))
    cells, key = random_cells(chem, GRID, 11), jax.random.PRNGKey(2)
    assert_same_cells(native_pass(index, cells, slow, key, 1), reference_pass(index, cells, slow, key, 1))


def test_fields_decay_to_zero_like_jax(chem) -> None:
    """XLA flushes subnormal numbers, so a field without sources reaches zero at the same tick in both."""
    cells, key = random_cells(chem, GRID, 4), jax.random.PRNGKey(0)
    faint = cells.odor.astype(jnp.float32) * 1e-36
    cells = cells.replace(material=jnp.zeros_like(cells.material), odor=faint.astype(jnp.bfloat16))
    expected = actual = cells
    for tick in range(60):
        expected = reference_pass(FIELDS, expected, chem, key, tick)
        actual = native_pass(FIELDS, actual, chem, key, tick)
        assert_same_cells(actual, expected, f"tick={tick}")
    assert not np.asarray(expected.odor.astype(jnp.float32)).any()


def test_settled_cells_keep_their_temperature(chem) -> None:
    """Equal temperatures between boundary rows of the same temperature do not change, whatever the draws are."""
    even = chem.replace(geo_temp=jnp.float32(20.0), sky_temp=jnp.float32(20.0))
    cells = random_cells(chem, GRID, 4)
    cells = cells.replace(material=jnp.zeros_like(cells.material), temp=jnp.full_like(cells.temp, 20.0))
    assert_same_cells(native_pass(HEAT, cells, even, jax.random.PRNGKey(5), 0), cells)


def test_moisture_pass_without_moisture_does_nothing(chem) -> None:
    cells = random_cells(chem, GRID, 4).replace(moisture=None)
    assert_same_cells(run_native_ticks(cells, chem, jax.random.PRNGKey(0), 0, 1, (MOISTURE,), (1,), 0), cells)
