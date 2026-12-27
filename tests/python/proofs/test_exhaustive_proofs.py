"""Check every input of small finite domains, and every content of code that only rearranges cells (ADR 0027)."""

import itertools

import numpy as np
import pytest
from _rotation_reference import rot_point, rotate_xz

from evolutionary_neural_networks.scenarios.evolution.placement import restore_order
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells
from evolutionary_neural_networks.sim_adapter.cells import Config


@pytest.mark.parametrize("side", range(4))
def test_grid_rotation_moves_each_cell_to_its_rotated_point(side):
    for size in range(1, 21):
        labels = np.arange(size * size).reshape(size, 1, size)
        rotated = rotate_xz(labels, side)
        for x, z in itertools.product(range(size), repeat=2):
            to_x, to_z = rot_point(x, z, side, size)
            assert rotated[to_x, 0, to_z] == labels[x, 0, z]
        assert np.array_equal(np.sort(rotated, axis=None), np.arange(size * size))


@pytest.mark.parametrize("side", range(4))
def test_rotated_stage3_matches_every_cell_of_the_reference(chem, side):
    for size in range(12, 21, 2):
        grid = Config(size, 6, size)
        base, _, _ = build_stage3_cells(grid, chem, seed=13, side=0)
        rotated, _, _ = build_stage3_cells(grid, chem, seed=13, side=side)
        np.testing.assert_array_equal(rotated.material.numpy(), rotate_xz(base.material.numpy(), side))


@pytest.mark.parametrize("size", range(1, 7))
def test_restore_order_undoes_every_placement(size):
    fitness = np.arange(3 * size).reshape(3, size)  # Callers pass one row for each world seed.
    for order in itertools.permutations(range(size)):
        np.testing.assert_array_equal(restore_order(fitness[:, list(order)], np.array(order)), fitness)
