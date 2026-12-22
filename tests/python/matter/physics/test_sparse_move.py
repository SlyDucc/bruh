"""Compare sparse batch movement to the full grid including payloads and shell crossings."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _random_field_cells

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.physics.move import move_pass, sparse_move_batch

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


def test_mixed_phases_use_reference(chem):
    """World ticks can differ after reset even when the block list has room."""
    dense = _random_field_cells(chem)
    cells = jax.tree.map(lambda x: jnp.stack([x, x]), dense)
    keys = jax.random.split(jax.random.PRNGKey(11))
    phases = jnp.array([1, 6])
    reference = jax.vmap(lambda c, k, p: move_pass(c, chem, k, p))
    result, fallback = jax.jit(lambda c, k, p: sparse_move_batch(c, chem, k, p, 128))(cells, keys, phases)
    assert fallback
    _compare(jax.jit(reference)(cells, keys, phases), result)


def test_movement_batch_rule(chem):
    """Check the rollout vmap rule with shared cells, per-world keys and traced phases."""
    from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, movement_passes

    assert movement_passes(None) is DEFAULT_PASSES
    with pytest.raises(ValueError, match="positive"):
        movement_passes(0)
    cells = _random_field_cells(chem)
    keys = jax.random.split(jax.random.PRNGKey(13))
    move = movement_passes(128)[0]
    batch = jax.jit(jax.vmap(lambda c, k, p: move(c, chem, k, p), in_axes=(None, 0, 0)))
    reference = jax.jit(jax.vmap(lambda c, k, p: move_pass(c, chem, k, p), in_axes=(None, 0, 0)))
    for phases in (jnp.array([2, 2]), jnp.array([2, 7])):
        _compare(reference(cells, keys, phases), batch(cells, keys, phases))


def test_movement_passes_with_fluid_cells_matches_default(chem):
    """Sparse movement_passes(capacity) must match DEFAULT_PASSES bit-for-bit on FluidCells."""
    from evolutionary_neural_networks.matter.fluids.flow import enable_flow
    from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, movement_passes, run_tick

    water = chem.names.index("water")
    base = initial_cells(Config(8, 8, 8), chem)
    base = base.replace(material=base.material.at[4, 4, 4].set(water))
    fluid = enable_flow(base, chem)
    batch_fluid = jax.tree.map(lambda x: jnp.stack([x, x]), fluid)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    sparse_passes = movement_passes(128)
    step_default = jax.jit(
        jax.vmap(lambda c, k, t: run_tick(c, chem, k, t, passes=DEFAULT_PASSES), in_axes=(0, 0, None))
    )
    step_sparse = jax.jit(jax.vmap(lambda c, k, t: run_tick(c, chem, k, t, passes=sparse_passes), in_axes=(0, 0, None)))
    a, b = batch_fluid, batch_fluid
    moved_tick = None
    for tick in range(10):
        t = jnp.asarray(tick, jnp.int32)
        prev_a = a
        a = step_default(a, keys, t)
        b = step_sparse(b, keys, t)
        _compare(a, b)
        if moved_tick is None and not np.array_equal(np.asarray(a.material), np.asarray(batch_fluid.material)):
            moved_tick = tick
            single = jax.tree.map(lambda x: x[0], prev_a)
            _compare(
                run_tick(single, chem, keys[0], tick, passes=DEFAULT_PASSES),
                run_tick(single, chem, keys[0], tick, passes=sparse_passes),
            )
    assert moved_tick is not None
