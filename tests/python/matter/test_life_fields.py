"""Tests for the life, charge, and fields passes (ADR 0012, slice 5).

Exact cases run one pass at phase 0 on small grids. Life keys were
picked by an offline probe: the germination key makes the seed
draw fall below its chance at the seed cell with a water neighbor,
and the spread key makes a plant seed one face neighbor. Charge
and fields cases use hand-computed values from the pass formulas.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.charge import CHARGE_RATE, charge_pass
from evolutionary_neural_networks.matter.passes.fields import DECAY, DIFFUSE_RATE, fields_pass
from evolutionary_neural_networks.matter.passes.life import SOLID_LIGHT_TRANSMISSION, life_pass

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
KEY_GERMINATE = 42
KEY_SPREAD = 225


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


def _with_age(cells: Cells, updates: dict[tuple[int, int, int], int]) -> Cells:
    """Return cells with the given age values set."""
    age = np.array(cells.age)
    for coord, value in updates.items():
        age[coord] = value
    return cells.replace(age=jnp.asarray(age, dtype=jnp.uint8))


def _with_charge(cells: Cells, updates: dict[tuple[int, int, int], int]) -> Cells:
    """Return cells with the given charge values set."""
    charge = np.array(cells.charge)
    for coord, value in updates.items():
        charge[coord] = value
    return cells.replace(charge=jnp.asarray(charge, dtype=jnp.int8))


def test_seed_germinates_with_water_neighbor(chem: Chemistry) -> None:
    """A seed beside water becomes a plant under the probed key, with age reset."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "seed", (4, 3, 3): "water"})
    cells = _with_age(cells, {(3, 3, 3): 7})
    out = life_pass(cells, chem, jax.random.PRNGKey(KEY_GERMINATE), 0)
    assert int(out.material[3, 3, 3]) == _name_id(chem, "plant")
    assert int(out.age[3, 3, 3]) == 0


def test_seed_without_water_neighbor_stays_seed(chem: Chemistry) -> None:
    """The same probed key leaves a seed with no water neighbor unchanged."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "seed"})
    out = life_pass(cells, chem, jax.random.PRNGKey(KEY_GERMINATE), 0)
    assert int(out.material[3, 3, 3]) == _name_id(chem, "seed")
    assert int(out.age[3, 3, 3]) == 1


def test_age_chain_and_cap(chem: Chemistry) -> None:
    """Plant at max age becomes fruit, fruit becomes rot, and age caps at 255."""
    cells = _cells_with(chem, 8, {(2, 2, 2): "plant", (3, 2, 2): "plant", (4, 2, 2): "fruit", (5, 2, 2): "rock"})
    cells = _with_age(cells, {(2, 2, 2): 38, (3, 2, 2): 39, (4, 2, 2): 39, (5, 2, 2): 255})
    out = life_pass(cells, chem, jax.random.PRNGKey(0), 0)
    assert int(out.material[2, 2, 2]) == _name_id(chem, "plant") and int(out.age[2, 2, 2]) == 39
    assert int(out.material[3, 2, 2]) == _name_id(chem, "fruit") and int(out.age[3, 2, 2]) == 0
    assert int(out.material[4, 2, 2]) == _name_id(chem, "rot") and int(out.age[4, 2, 2]) == 0
    assert int(out.material[5, 2, 2]) == _name_id(chem, "rock") and int(out.age[5, 2, 2]) == 255


def test_light_column_shadow(chem: Chemistry) -> None:
    """A solid at the top interior row quarters the light below it, per the formula."""
    cells = _cells_with(chem, 8, {(3, 6, 3): "rock"})
    out = life_pass(cells, chem, jax.random.PRNGKey(0), 0)
    column = np.array(out.light[3, :, 3]).astype(np.float32)
    expected = np.array([0.0625] * 6 + [0.25, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(column, expected)
    plain = life_pass(initial_cells(Config(8, 8, 8), chem), chem, jax.random.PRNGKey(0), 0)
    assert float(plain.light[3, 5, 3]) == SOLID_LIGHT_TRANSMISSION
    assert float(plain.light[3, 5, 3]) > float(out.light[3, 5, 3])


def test_emit_any_never_overwrites_rock(chem: Chemistry) -> None:
    """A plant ringed by rock seeds nothing, whatever neighbor the draw picks."""
    plant = (3, 3, 3)
    faces = [(4, 3, 3), (2, 3, 3), (3, 4, 3), (3, 2, 3), (3, 3, 4), (3, 3, 2)]
    cells = _cells_with(chem, 8, {plant: "plant", **{face: "rock" for face in faces}})
    for seed in range(5):
        out = life_pass(cells, chem, jax.random.PRNGKey(seed), 0)
        np.testing.assert_array_equal(np.array(out.material), np.array(cells.material))


def test_plant_spreads_seed_to_air(chem: Chemistry) -> None:
    """Under the probed key a plant emits a seed into one air face neighbor."""
    cells = _cells_with(chem, 4, {(1, 1, 1): "plant"})
    out = life_pass(cells, chem, jax.random.PRNGKey(KEY_SPREAD), 0)
    material = np.array(out.material)
    assert int(material[1, 1, 1]) == _name_id(chem, "plant")
    assert int(np.sum(material == _name_id(chem, "seed"))) == 1


def test_life_determinism(chem: Chemistry) -> None:
    """The same key gives the same life pass result field by field."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "seed", (4, 3, 3): "water", (2, 4, 2): "plant"})
    first = life_pass(cells, chem, jax.random.PRNGKey(KEY_GERMINATE), 0)
    second = life_pass(cells, chem, jax.random.PRNGKey(KEY_GERMINATE), 0)
    for name in ("material", "age", "burn", "light"):
        np.testing.assert_array_equal(np.array(getattr(first, name)), np.array(getattr(second, name)))


def test_charge_spreads_along_conductors_only(chem: Chemistry) -> None:
    """Charge 100 gives 85 to its cell and 15 to the next conductor; rock keeps its 50."""
    cells = _cells_with(chem, 8, {(2, 2, 2): "chargedmetal", (3, 2, 2): "chargedmetal", (4, 2, 2): "rock"})
    cells = _with_charge(cells, {(2, 2, 2): 100, (4, 2, 2): 50})
    out = charge_pass(cells, chem, jax.random.PRNGKey(0), 0)
    source_expected = round(100 + CHARGE_RATE * (0 - 100))
    neighbor_expected = round(CHARGE_RATE * 100)
    assert int(out.charge[2, 2, 2]) == source_expected
    assert int(out.charge[3, 2, 2]) == neighbor_expected
    assert int(out.charge[4, 2, 2]) == 50
    assert int(out.material[4, 2, 2]) == _name_id(chem, "rock")


def test_charged_metal_transforms_when_charge_nonzero(chem: Chemistry) -> None:
    """A metal cell with stored charge becomes chargedmetal and discharges to zero."""
    cells = _cells_with(chem, 8, {(3, 3, 3): "metal", (5, 3, 3): "metal"})
    cells = _with_charge(cells, {(3, 3, 3): 10})
    out = charge_pass(cells, chem, jax.random.PRNGKey(0), 0)
    assert int(out.material[3, 3, 3]) == _name_id(chem, "chargedmetal")
    assert int(out.charge[3, 3, 3]) == 0
    assert int(out.material[5, 3, 3]) == _name_id(chem, "metal")


def test_fields_single_source_exact_then_diffuses(chem: Chemistry) -> None:
    """One smoke cell pools odor 0.5/8 in tick one, then diffusion reaches neighbors."""
    cells = _cells_with(chem, 8, {(2, 2, 2): "smoke"})
    pooled = float(chem.odor[_name_id(chem, "smoke")]) / 8.0
    first = fields_pass(cells, chem, jax.random.PRNGKey(0), 0)
    assert float(first.odor[1, 1, 1]) == pytest.approx(pooled, abs=1e-6)
    assert float(first.odor[2, 1, 1]) == 0.0
    second = fields_pass(first, chem, jax.random.PRNGKey(0), 0)
    source_expected = DECAY * (pooled + DIFFUSE_RATE * (0.0 - 6.0 * pooled)) + pooled
    neighbor_expected = DECAY * (DIFFUSE_RATE * pooled)
    assert float(second.odor[1, 1, 1]) == pytest.approx(source_expected, abs=1e-3)
    assert float(second.odor[2, 1, 1]) == pytest.approx(neighbor_expected, abs=1e-3)


def test_fields_decay_without_sources(chem: Chemistry) -> None:
    """A uniform coarse field decays by DECAY per tick when no material adds odor."""
    cells = initial_cells(Config(8, 8, 8), chem)
    cells = cells.replace(
        odor=jnp.full(cells.odor.shape, 1.0, dtype=jnp.bfloat16),
        sound=jnp.full(cells.sound.shape, 2.0, dtype=jnp.bfloat16),
    )
    out = fields_pass(cells, chem, jax.random.PRNGKey(0), 0)
    np.testing.assert_allclose(np.array(out.odor).astype(np.float32), DECAY, atol=2e-3)
    np.testing.assert_allclose(np.array(out.sound).astype(np.float32), 2.0 * DECAY, atol=4e-3)


def test_fields_determinism(chem: Chemistry) -> None:
    """The same key gives the same fields pass result field by field."""
    cells = _cells_with(chem, 8, {(2, 2, 2): "smoke"})
    first = fields_pass(cells, chem, jax.random.PRNGKey(3), 0)
    second = fields_pass(cells, chem, jax.random.PRNGKey(3), 0)
    np.testing.assert_array_equal(np.array(first.odor), np.array(second.odor))
    np.testing.assert_array_equal(np.array(first.sound), np.array(second.sound))
