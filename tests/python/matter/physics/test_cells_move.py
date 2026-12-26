"""Tests for cells, the move pass, and the step runner (ADR 0012).

Exact cases run one move pass at phase 0 on an 8x8x8 grid, with placements in block (1, 1, 1) (coordinates 2 and 3 on
each axis) so the swapped pairs are interior cells. On a 4x4x4 grid at phase 0 every interior cell pairs with a shell
cell, so no interior swap could run there. The sideways key was picked by an offline probe for a draw below the water
spread chance.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import (
    KEY_SIDEWAYS,
    KEY_VERTICAL,
    _cells_with,
    _expected_material,
    _name_id,
    _run_move,
    _shell_mask,
)

from evolutionary_neural_networks.matter.cells import (
    Config,
    block_offset,
    initial_cells,
)
from evolutionary_neural_networks.matter.chemistry import Chemistry

pytestmark = pytest.mark.xdist_group("passes")


def test_config_rejects_odd_and_small_dims() -> None:
    with pytest.raises(AssertionError):
        Config(5, 4, 4)
    with pytest.raises(AssertionError):
        Config(4, 3, 4)
    with pytest.raises(AssertionError):
        Config(4, 4, 7)
    with pytest.raises(AssertionError):
        Config(2, 4, 4)


def test_block_offset_bits() -> None:
    assert block_offset(0) == (0, 0, 0)
    assert block_offset(1) == (1, 0, 0)
    assert block_offset(2) == (0, 1, 0)
    assert block_offset(4) == (0, 0, 1)
    assert block_offset(7) == (1, 1, 1)
    assert block_offset(8) == (0, 0, 0)


def test_initial_cells_use_the_current_catalog_temperatures(chem: Chemistry) -> None:
    grid = Config(4, 6, 8)
    initial_cells(grid, chem)
    warmer = chem.replace(start_temp=chem.start_temp + 5.0)
    cells = initial_cells(grid, warmer)
    expected = warmer.start_temp[cells.material].astype(jnp.bfloat16)
    np.testing.assert_array_equal(cells.temp, expected)


def test_initial_cells_shell_shapes_and_dtypes(chem: Chemistry) -> None:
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


def test_sand_falls_over_air(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 3, 3): "sand"})
    temp = np.array(cells.temp)
    temp[3, 3, 3] = np.float32(99.0)
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    assert out is not cells
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "sand"}))
    expected_temp = np.array(cells.temp)
    expected_temp[3, 3, 3] = np.array(cells.temp)[3, 2, 3]
    expected_temp[3, 2, 3] = np.float32(99.0)
    np.testing.assert_array_equal(np.array(out.temp), expected_temp)


def test_water_falls_over_air(chem: Chemistry, canonical_pass_jits) -> None:
    _, out = _run_move(chem, 8, {(3, 3, 3): "water"}, KEY_VERTICAL, runner=canonical_pass_jits["move"])
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 2, 3): "water"}))


def test_steam_rises_under_water(chem: Chemistry, canonical_pass_jits) -> None:
    """Steam under water exchanges upward because water is denser."""
    _, out = _run_move(
        chem, 8, {(3, 2, 3): "steam", (3, 3, 3): "water"}, KEY_VERTICAL, runner=canonical_pass_jits["move"]
    )
    expected = _expected_material(chem, 8, {(3, 3, 3): "steam", (3, 2, 3): "water"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_rock_stays_over_air(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 3, 3): "rock"})
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(3, 3, 3): "rock"}))


def test_powder_diagonal_slide_when_supported(chem: Chemistry, canonical_pass_jits) -> None:
    _, out = _run_move(
        chem, 8, {(3, 3, 3): "sand", (3, 2, 3): "rock"}, KEY_VERTICAL, runner=canonical_pass_jits["move"]
    )
    expected = _expected_material(chem, 8, {(2, 2, 3): "sand", (3, 2, 3): "rock"})
    np.testing.assert_array_equal(np.array(out.material), expected)


def test_liquid_moves_sideways_to_a_drop(chem: Chemistry, canonical_pass_jits) -> None:
    """The block holds no drop, because the air below the neighbor lies in the block under it."""
    ledge = {(3, 1, 3): "rock"}
    _, out = _run_move(chem, 8, {(3, 2, 3): "water", **ledge}, KEY_SIDEWAYS, runner=canonical_pass_jits["move"])
    np.testing.assert_array_equal(np.array(out.material), _expected_material(chem, 8, {(2, 2, 3): "water", **ledge}))


def test_rising_warm_air_does_not_hold_back_water(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells_with(chem, 8, {(3, 3, 3): "water", (3, 2, 3): "rock"})
    cells = cells.replace(temp=cells.temp.at[2, 2, 3].set(200).at[2, 3, 3].set(0))
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    np.testing.assert_array_equal(
        np.array(out.material), _expected_material(chem, 8, {(2, 2, 3): "water", (3, 2, 3): "rock"})
    )


def test_rising_warm_air_holds_back_a_powder(chem: Chemistry, canonical_pass_jits) -> None:
    """Without this order, heaps slide more often and ecosystem worlds lose plants (ADR 0036)."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "sand", (3, 2, 3): "rock", (2, 2, 2): "rock", (3, 2, 2): "rock"})
    cells = cells.replace(temp=cells.temp.at[2, 2, 3].set(200).at[2, 3, 3].set(0))
    out = canonical_pass_jits["move"](cells, jax.random.PRNGKey(KEY_VERTICAL), jnp.asarray(0, jnp.int32))
    np.testing.assert_array_equal(np.array(out.material), np.array(cells.material))
    assert float(out.temp[2, 3, 3]) == 200


def test_conservation_over_eight_ticks(chem: Chemistry, canonical_pass_jits, canonical_run_tick) -> None:
    """Eight move ticks keep each material count exact; all passes keep the shell.

    The move pass alone runs for the counts, because the other default passes change materials by design. Per-tick
    keys fold in exactly as `run_tick` folds them. The count run needs 8 ticks because the tick index is the phase and
    conservation must hold at every phase. The shell run needs only 2: the shell property is not phase-specific.
    """
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    names = ("air", "sand", "water", "steam", "rock", "oil", "soil")
    ids = np.array([_name_id(chem, name) for name in names], dtype=np.uint8)
    rng = np.random.default_rng(7)
    material[1:-1, 1:-1, 1:-1] = rng.choice(ids, size=(6, 6, 6))
    cells = cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))
    before = np.bincount(np.array(cells.material).ravel(), minlength=len(chem.names))
    key = jax.random.PRNGKey(0)
    out = cells
    for tick in range(8):
        out = canonical_pass_jits["move"](out, jax.random.fold_in(key, tick * 16), jnp.asarray(tick, jnp.int32))
    after = np.bincount(np.array(out.material).ravel(), minlength=len(chem.names))
    np.testing.assert_array_equal(after, before)
    all_passes = cells
    for tick in range(2):
        all_passes = canonical_run_tick(all_passes, key, tick)
    shell = _shell_mask(8)
    assert np.all(np.array(all_passes.material)[shell] == _name_id(chem, "bedrock"))
