"""Compare sparse batch movement to the full grid including payloads and shell crossings."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _random_field_cells

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.passes.move import move_pass, sparse_move_batch

pytestmark = pytest.mark.xdist_group("passes")


def _compare(expected, actual):
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(left, right)


def test_sparse_replay(chem):
    """Replay all offsets with quiet and dense worlds in the same batch."""
    quiet = initial_cells(Config(8, 8, 8), chem)
    dense = _random_field_cells(chem)
    cells = jax.tree.map(lambda a, b: jnp.stack([a, b, b]), quiet, dense)
    reference = jax.jit(jax.vmap(lambda c, k, p: move_pass(c, chem, k, p), in_axes=(0, 0, None)))
    sparse = jax.jit(lambda c, k, p: sparse_move_batch(c, chem, k, p, capacity=128))
    for tick in range(16):
        keys = jax.random.split(jax.random.PRNGKey(tick), 3)
        expected = reference(cells, keys, tick % 8)
        cells, overflow = sparse(cells, keys, tick % 8)
        assert not overflow
        _compare(expected, cells)


def test_sparse_overflow_by_one(chem):
    """Force zero, exactly one, then two active blocks with capacity one."""
    quiet = initial_cells(Config(8, 8, 8), chem)
    cells = jax.tree.map(lambda a: jnp.stack([a, a]), quiet)
    keys = jax.random.split(jax.random.PRNGKey(42))
    sparse = jax.jit(lambda c: sparse_move_batch(c, chem, keys, 0, capacity=1))
    reference = jax.jit(jax.vmap(lambda c, k: move_pass(c, chem, k, 0)))
    for count in range(3):
        material = cells.material.at[:count, 2, 3, 2].set(chem.names.index("water"))
        start = cells.replace(material=material)
        result, overflow = sparse(start)
        assert bool(overflow) == (count > 1)
        _compare(reference(start, keys), result)
