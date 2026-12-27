"""Check every input of small finite domains, and every content of code that only rearranges cells (ADR 0027)."""

import itertools

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evolution.placement import restore_order
from evolutionary_neural_networks.scenarios.tasks.grid_ops import rot_point, rotate_grid


@pytest.mark.parametrize("side", range(4))
def test_grid_rotation_moves_each_cell_to_its_rotated_point(side):
    for size in range(1, 21):
        labels = np.arange(size * size).reshape(size, 1, size)
        rotated = rotate_grid(labels, side)
        for x, z in itertools.product(range(size), repeat=2):
            to_x, to_z = rot_point(x, z, side, size)
            assert rotated[to_x, 0, to_z] == labels[x, 0, z]
        assert np.array_equal(np.sort(rotated, axis=None), np.arange(size * size))


@pytest.mark.parametrize("size", range(1, 7))
def test_restore_order_undoes_every_placement(size):
    fitness = np.arange(3 * size).reshape(3, size)  # Callers pass one row for each world seed.
    for order in itertools.permutations(range(size)):
        np.testing.assert_array_equal(restore_order(fitness[:, list(order)], np.array(order)), fitness)
