"""Replay CUDA support against the JAX reference for tiled columns, broken materials and falling runs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_harness_helpers import assert_pass_matches_reference, first_difference

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.physics.support import cuda_support_pass, support_pass
from sim import native

pytestmark = pytest.mark.xdist_group("passes")


def _checked_step(cells, chem):
    key = jax.random.PRNGKey(0)
    candidate = jax.jit(lambda c: cuda_support_pass(c, chem, key, 0))
    assert candidate.lower(cells).as_text().count("stablehlo.custom_call @sim_ticks(") == 1
    result = candidate(cells)
    with native.reference():
        expected = jax.jit(lambda c: support_pass(c, chem, key, 0))(cells)
    assert first_difference(result, expected) is None
    return result


def test_native_support_above_one_word(chem):
    """The native support pass handles the first even height above a word."""
    cells = initial_cells(Config(8, 34, 8), chem)
    material = cells.material.at[4, 32, 4].set(chem.names.index("rock"))
    result = _checked_step(cells.replace(material=material), chem)
    assert int(result.material[4, 31, 4]) == chem.names.index("rock")


def test_support_tile_boundary_and_top_bit(cuda_library, chem):
    """Support crosses the three-column halo on both axes and travels down from bit 31."""
    cells = initial_cells(Config(36, 32, 40), chem)
    wood, ash = (chem.names.index(name) for name in ("wood", "ash"))
    material = np.asarray(cells.material).copy()
    material[23, :, 5] = wood
    material[24:28, 30, 5] = wood
    material[10, :, 23] = wood
    material[10, 12, 24:28] = wood
    material[16, :, 16] = wood
    material[17, 31, 16] = wood
    material[18, 29:32, 16] = wood
    result = _checked_step(cells.replace(material=jnp.asarray(material), moisture=None), chem)
    np.testing.assert_array_equal(result.material[24:28, 30, 5], [wood, wood, wood, ash])
    np.testing.assert_array_equal(result.material[10, 12, 24:28], [wood, wood, wood, ash])
    np.testing.assert_array_equal(result.material[18, 29:32, 16], [ash, wood, wood])


def test_support_break_product_can_be_displaced(cuda_library, chem):
    """Only the unsupported glass changes to water before the rock above tries to drop."""
    glass, rock, water, clay = (chem.names.index(name) for name in ("glass", "rock", "water", "clay"))
    chem = chem.replace(break_into=chem.break_into.at[glass].set(water))
    cells = initial_cells(Config(12, 12, 10), chem)
    material = np.asarray(cells.material).copy()
    material[4, 3, 4] = clay
    for x in (4, 8):
        material[x, 4, 4] = glass
        material[x, 5:8, 4] = rock
    payload = jnp.full(material.shape, 43, jnp.uint8)
    result = _checked_step(
        cells.replace(material=jnp.asarray(material), moisture=payload, burn=payload, age=payload), chem
    )
    np.testing.assert_array_equal(result.material[4, 4:8, 4], [glass, rock, rock, rock])
    np.testing.assert_array_equal(result.material[8, 4:8, 4], [rock, rock, rock, water])
    for field in (result.age, result.burn, result.moisture):
        np.testing.assert_array_equal(field[8, 4:8, 4], [43, 43, 43, 0])


@pytest.mark.parametrize("grid", [Config(32, 16, 32), Config(10, 32, 36), Config(8, 4, 6)])
def test_support_mixed_batch(cuda_library, chem, grid):
    """Randomize shell cells and payloads to expose boundary errors and lost fields."""
    rng = np.random.default_rng(47)
    cells = jax.tree.map(lambda a: jnp.stack([a, a, a]), initial_cells(grid, chem))
    shape = cells.material.shape

    def random_ids(count=256):
        return jnp.asarray(rng.integers(count, size=shape, dtype=np.uint8))

    cells = cells.replace(
        material=random_ids(len(chem.names)),
        temp=jnp.asarray(rng.uniform(-250, 400, size=shape), dtype=jnp.bfloat16),
        age=random_ids(),
        burn=random_ids(),
        moisture=random_ids(),
        charge=random_ids().astype(jnp.int8),
        dig_progress=random_ids(),
    )
    assert_pass_matches_reference(
        cuda_support_pass, support_pass, cells, chem, jax.random.PRNGKey(91), scene="support", batched=True
    )
