"""Tests for deterministic extra dry-ground food placement in EnvironmentMix."""

from __future__ import annotations

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.environments import EXTRA_FOODS, EnvironmentMix, add_extra_food
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import POWDER, SOLID


def test_extra_food_zero_density_is_identity(chem):
    mix = EnvironmentMix.from_options("ecosystem", extra_food_density=0.0)
    base = EnvironmentMix.from_options("ecosystem")
    grid = Config(16, 10, 16)
    cells_a = mix.build(grid, chem, seed=7)
    cells_b = base.build(grid, chem, seed=7)
    np.testing.assert_array_equal(cells_a.material, cells_b.material)
    raw = np.asarray(cells_b.material)
    assert add_extra_food(raw, chem, seed=7, density=0.0) is raw


@pytest.mark.parametrize("name", ["highlands", "sinkholes"])
def test_extra_food_is_deterministic_and_places_on_dry_ground(chem, name):
    grid = Config(16, 10, 16)
    base_mix = EnvironmentMix.from_options(name)
    rich_mix = EnvironmentMix.from_options(name, extra_food_density=0.05)
    base_mat = np.asarray(base_mix.build(grid, chem, seed=11).material)
    rich_a = np.asarray(rich_mix.build(grid, chem, seed=11).material)
    rich_b = np.asarray(rich_mix.build(grid, chem, seed=11).material)
    np.testing.assert_array_equal(rich_a, rich_b)

    changed = np.argwhere(rich_a != base_mat)
    assert len(changed) > 0
    food_ids = {chem.names.index(name) for name in EXTRA_FOODS}
    empty = np.asarray(chem.empty)
    state = np.asarray(chem.state)
    edible = np.asarray(chem.edible) > 0
    for x, y, z in changed:
        assert int(rich_a[x, y, z]) in food_ids
        assert empty[base_mat[x, y, z]]
        below = int(base_mat[x, y - 1, z])
        assert state[below] in (SOLID, POWDER)
        assert not edible[below]
        assert 1 <= x < rich_a.shape[0] - 1 and 1 <= z < rich_a.shape[2] - 1


def test_extra_food_rejects_invalid_density(chem):
    with pytest.raises(ValueError, match="extra_food_density"):
        EnvironmentMix.from_options("ecosystem", extra_food_density=-0.01)
    with pytest.raises(ValueError, match="extra_food_density"):
        add_extra_food(np.zeros((4, 4, 4), dtype=np.int32), chem, seed=0, density=float("nan"))
