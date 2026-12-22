"""Check every input of small finite domains, and every content of code that only rearranges cells (ADR 0027)."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import block_offset, from_corners, to_corners
from evolutionary_neural_networks.matter.chemistry.react import _merge_pairs, _select_pairs
from evolutionary_neural_networks.matter.fluids.flow import _cycles
from evolutionary_neural_networks.scenarios.evolution.placement import restore_order
from evolutionary_neural_networks.scenarios.tasks.grid_ops import rot_point, rotate_grid


def _parcels_after_cycles(targets: np.ndarray) -> np.ndarray:
    """Walk from each vertex. Only a walk that returns to its start carries that vertex's parcel."""
    maps, size = targets.shape
    rows, start = np.arange(maps)[:, None], np.broadcast_to(np.arange(size), targets.shape)
    at, returns = start, np.zeros(targets.shape, bool)
    for _ in range(size):
        at = targets[rows, at]
        returns |= at == start
    sources = start.copy()
    world, vertex = np.nonzero(returns)
    sources[world, targets[world, vertex]] = vertex
    return sources


@pytest.mark.parametrize("size", range(1, 7))
def test_cycle_search_is_correct_for_every_small_graph(size):
    targets = np.array(list(itertools.product(range(size), repeat=size)), np.int32)
    expected = _parcels_after_cycles(targets)
    found = np.asarray(jax.vmap(lambda target: _cycles(target, jnp.arange(size)))(targets))
    np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(np.sort(found, axis=1), np.broadcast_to(np.arange(size), found.shape))
    # Leaving every parcel in place also conserves parcels, so conservation alone would miss a lost cycle.
    assert size == 1 or (found != np.arange(size)).any()


@pytest.mark.parametrize("shape", [(4, 4, 4), (8, 6, 4)])
def test_blocks_and_reaction_pairs_rejoin_without_loss(shape):
    """The code never reads a cell value to place it, so distinct labels cover every content of the grid."""
    labels = jnp.arange(np.prod(shape), dtype=jnp.int32).reshape(shape)
    for phase in range(8):
        offset = block_offset(phase)
        corners = to_corners(labels, offset)
        np.testing.assert_array_equal(from_corners(corners, offset), labels)
        for axis in range(3):
            pairs = _select_pairs(corners, jnp.int32(axis))
            np.testing.assert_array_equal(jnp.stack(_merge_pairs(*pairs, jnp.int32(axis))), jnp.stack(corners))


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
    genomes = np.arange(size)
    for order in itertools.permutations(range(size)):
        np.testing.assert_array_equal(restore_order(genomes[list(order)], np.array(order)), genomes)
