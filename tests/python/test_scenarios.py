"""Fast CPU tests for the seeded ecosystem generator and sweep parameters.

The generator is world content in `scenarios/`, so it is tested here
on tiny and default grids. No gate script runs under pytest.
"""

from pathlib import Path

import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog, rate_to_chance
from evolutionary_neural_networks.matter.schema_base import LIQUID
from evolutionary_neural_networks.scenarios.ecosystem import build_ecosystem_cells, material_id
from evolutionary_neural_networks.scenarios.sweep_params import SweepParams, apply_sweep_params

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
TINY_GRID = Config(12, 10, 12)


@pytest.fixture(scope="module")
def chem():
    return compile_catalog(CATALOG_DIR)


def _counts(material, chem) -> dict[str, int]:
    return {name: int((material == material_id(chem, name)).sum()) for name in chem.names}


def _edible_count(material, chem) -> int:
    energy = np.asarray(chem.energy, dtype=np.float64)
    toxicity = np.asarray(chem.toxicity, dtype=np.float64)
    edible_ids = np.nonzero((energy > 0) & (toxicity <= 0))[0]
    return int(np.isin(material, edible_ids).sum())


def test_ecosystem_deterministic_per_seed(chem) -> None:
    first = build_ecosystem_cells(TINY_GRID, chem, 0)
    again = build_ecosystem_cells(TINY_GRID, chem, 0)
    np.testing.assert_array_equal(np.asarray(first.material), np.asarray(again.material))
    np.testing.assert_array_equal(np.asarray(first.burn), np.asarray(again.burn))


def test_ecosystem_differs_across_seeds(chem) -> None:
    seed0 = build_ecosystem_cells(TINY_GRID, chem, 0)
    seed1 = build_ecosystem_cells(TINY_GRID, chem, 1)
    assert not np.array_equal(np.asarray(seed0.material), np.asarray(seed1.material))


def test_ecosystem_required_features_on_tiny_grid(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 0)
    material = np.asarray(cells.material)
    counts = _counts(material, chem)
    for name in ("soil", "rock", "clay", "water", "sand", "plant", "seed", "fruit", "wood", "fire", "oil"):
        assert counts[name] >= 1, name
    assert _edible_count(material, chem) >= 1
    fire_id = material_id(chem, "fire")
    assert (np.asarray(cells.burn)[material == fire_id] > 0).all()


def test_ecosystem_no_solid_above_water_at_tick_zero(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 0)
    material = np.asarray(cells.material)
    empty = np.asarray(chem.empty, dtype=bool)
    state = np.asarray(chem.state)
    above = material[:, 1:, :]
    capped = (material[:, :-1, :] == material_id(chem, "water")) & ~empty[above] & (state[above] != LIQUID)
    assert not capped.any()


def test_ecosystem_valid_material_ids(chem) -> None:
    cells = build_ecosystem_cells(TINY_GRID, chem, 1)
    material = np.asarray(cells.material)
    assert material.min() >= 0
    assert material.max() < len(chem.names)


def test_ecosystem_tiny_grid_does_not_crash(chem) -> None:
    cells = build_ecosystem_cells(Config(8, 8, 8), chem, 3)
    material = np.asarray(cells.material)
    assert material.shape == (8, 8, 8)
    assert _counts(material, chem)["water"] >= 1


def test_ecosystem_default_grid_edible_at_least_15(chem) -> None:
    cells = build_ecosystem_cells(Config(32, 16, 32), chem, 0)
    assert _edible_count(np.asarray(cells.material), chem) >= 15


def test_apply_sweep_params_updates_fields_and_keeps_base(chem) -> None:
    soil_id = material_id(chem, "soil")
    mud_id = material_id(chem, "mud")
    plant_id = material_id(chem, "plant")
    wood_id = material_id(chem, "wood")
    base_heat = float(chem.heat_speedup)
    base_emit = float(np.asarray(chem.emit_chance)[soil_id, 0])
    base_age = int(np.asarray(chem.max_age)[plant_id])
    base_flammability = float(np.asarray(chem.flammability)[wood_id])
    base_burn_heat = float(np.asarray(chem.burn_heat)[plant_id])

    params = SweepParams(
        heat_speedup=800000.0,
        soil_emit_rate=0.01,
        mud_emit_rate=0.02,
        plant_emit_rate=0.2,
        plant_max_age=99,
        flammability_scale=1.5,
        burn_heat_scale=2.0,
    )
    swept = apply_sweep_params(chem, params)
    tick_s = float(chem.tick_s)

    assert float(swept.heat_speedup) == pytest.approx(800000.0)
    assert float(np.asarray(swept.emit_chance)[soil_id, 0]) == pytest.approx(rate_to_chance(0.01, tick_s))
    assert float(np.asarray(swept.emit_chance)[mud_id, 0]) == pytest.approx(rate_to_chance(0.02, tick_s))
    assert float(np.asarray(swept.emit_chance)[plant_id, 0]) == pytest.approx(rate_to_chance(0.2, tick_s))
    assert int(np.asarray(swept.max_age)[plant_id]) == 99
    assert float(np.asarray(swept.flammability)[wood_id]) == pytest.approx(min(1.0, base_flammability * 1.5))
    assert float(np.asarray(swept.burn_heat)[plant_id]) == pytest.approx(base_burn_heat * 2.0)

    assert float(chem.heat_speedup) == pytest.approx(base_heat)
    assert float(np.asarray(chem.emit_chance)[soil_id, 0]) == pytest.approx(base_emit)
    assert int(np.asarray(chem.max_age)[plant_id]) == base_age
