"""Replay CUDA heat diffusion, phase changes and seeded temperature rounding against JAX on the same GPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_harness_helpers import assert_pass_matches_reference, first_difference

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.physics.heat import cuda_heat_pass, heat_pass
from sim import native

pytestmark = pytest.mark.xdist_group("passes")


def test_heat_insulated_thresholds_and_boundaries(cuda_library, chem):
    """Use fixed boundary temperatures and exact transition thresholds to isolate the phase checks."""
    chem = chem.replace(
        diffusivity=jnp.zeros_like(chem.diffusivity), geo_temp=jnp.float32(120), sky_temp=jnp.float32(-5)
    )
    cells = initial_cells(Config(6, 4, 10), chem)
    water, ice, steam = (chem.names.index(name) for name in ("water", "ice", "steam"))
    cells = cells.replace(
        material=jnp.full_like(cells.material, water),
        temp=jnp.full_like(cells.temp, 20).at[0, 1, :4].set(jnp.array([-1, 0, 100, 101], jnp.bfloat16)),
        age=jnp.full_like(cells.age, 3),
        burn=jnp.full_like(cells.burn, 4),
        moisture=None,
    )
    key = jax.random.PRNGKey(3)
    run = jax.jit(lambda c: cuda_heat_pass(c, chem, key, 0))
    assert run.lower(cells).as_text().count("stablehlo.custom_call @sim_ticks(") == 1
    result = run(cells)
    with native.reference():
        reference = jax.jit(lambda c: heat_pass(c, chem, key, 0))(cells)
    assert first_difference(result, reference) is None
    np.testing.assert_array_equal(result.material[:, 0, :], steam)
    np.testing.assert_array_equal(result.material[:, -1, :], ice)
    np.testing.assert_array_equal(result.material[0, 1, :4], [ice, water, water, steam])
    np.testing.assert_array_equal(result.burn[0, 1, :4], [0, 4, 4, 0])


@pytest.mark.parametrize("grid", [Config(32, 16, 32), Config(14, 10, 18)])
def test_heat_batched_replay(cuda_library, chem, grid):
    """Mix all material pairs at the edges and interior, with independent rounding keys per world."""
    rng = np.random.default_rng(318)
    base = initial_cells(grid, chem)
    cells = jax.tree.map(lambda x: jnp.stack([x] * 16), base)
    shape = cells.material.shape
    cells = cells.replace(
        material=jnp.asarray(rng.integers(len(chem.names), size=shape, dtype=np.uint8)),
        temp=jnp.asarray(rng.uniform(-200, 900, shape), jnp.bfloat16),
        burn=jnp.full(shape, 11, jnp.uint8),
        age=jnp.full(shape, 22, jnp.uint8),
        moisture=jnp.full(shape, 33, jnp.uint8),
    )
    assert_pass_matches_reference(
        cuda_heat_pass, heat_pass, cells, chem, jax.random.PRNGKey(93), scene="heat", batched=True
    )
