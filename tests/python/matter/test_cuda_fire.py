"""Compare CUDA fire spread, moisture loss, heat and burn products with JAX on the same GPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _reference_harness_helpers import assert_pass_matches_reference, first_difference

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry.fire import (
    AUTO_IGNITE_TEMP,
    MAX_BURN_TEMP,
    cuda_fire_pass,
    fire_pass,
)
from sim import native

pytestmark = pytest.mark.xdist_group("passes")


def test_fire_ignition_and_burnout(cuda_library, chem):
    """A corner fire ignites its neighbor without reaching across the grid or heating through a newly lit cell."""
    fire, wood, oil, smoke, air = (chem.names.index(name) for name in ("fire", "wood", "oil", "smoke", "air"))
    chem = chem.replace(flammability=chem.flammability.at[wood].set(1), burn_into=chem.burn_into.at[oil].set(-1))
    cells = initial_cells(Config(6, 4, 10), chem)
    material = np.full(cells.material.shape, air, np.uint8)
    material[0, 0, :] = wood
    material[0, 0, 0] = fire
    material[2, 0, 0] = oil
    material[3, 3, 3:5] = wood
    material[5, 3, 9] = fire
    cells = cells.replace(
        material=jnp.asarray(material),
        temp=jnp.full_like(cells.temp, 20).at[3, 3, 3:5].set(AUTO_IGNITE_TEMP).at[5, 3, 9].set(1200),
        burn=cells.burn.at[0, 0, 0].set(1).at[2, 0, 0].set(1).at[5, 3, 9].set(2),
        moisture=cells.moisture.at[3, 3, 4].set(128).at[2, 0, 0].set(200),
    )
    key = jax.random.PRNGKey(1)
    run = jax.jit(lambda c: cuda_fire_pass(c, chem, key, 0))
    assert run.lower(cells).as_text().count("stablehlo.custom_call @sim_ticks(") == 1
    result = run(cells)
    with native.reference():
        reference = jax.jit(lambda c: fire_pass(c, chem, key, 0))(cells)
    assert first_difference(result, reference) is None
    assert int(result.material[0, 0, 0]) == smoke
    assert int(result.material[2, 0, 0]) == air
    assert int(result.moisture[2, 0, 0]) == 0
    assert int(result.moisture[3, 3, 4]) == 104
    assert int(result.burn[0, 0, 1]) == int(result.burn[3, 3, 3]) == int(chem.burn_ticks[wood])
    assert int(result.burn[0, 0, -1]) == int(result.burn[3, 3, 4]) == 0
    assert float(result.temp[0, 0, 2]) == 20.0
    assert float(result.temp[5, 3, 9]) == MAX_BURN_TEMP


@pytest.mark.parametrize(("x64", "moist"), [(False, True), (True, True), (False, False)])
def test_fire_batched_replay(cuda_library, chem, x64, moist):
    """Use mixed fuels on the boundary and inside, with independent ignition draws in each world."""
    rng = np.random.default_rng(142)
    base = initial_cells(Config(14, 10, 18), chem)
    cells = jax.tree.map(lambda x: jnp.stack([x] * 4), base)
    shape = cells.material.shape
    kinds = [chem.names.index(name) for name in ("wood", "plant", "seed", "oil", "fire", "rock", "air")]
    chem = chem.replace(flammability=jnp.where(chem.flammability > 0, jnp.float32(0.7), 0.0))
    cells = cells.replace(
        material=jnp.asarray(rng.choice(kinds, shape), jnp.uint8),
        temp=jnp.asarray(rng.uniform(-30, 1200, shape), jnp.bfloat16),
        burn=jnp.asarray(rng.choice([0, 0, 1, 2, 3], shape), jnp.uint8),
        moisture=jnp.asarray(rng.integers(0, 256, size=shape, dtype=np.uint8)) if moist else None,
    )
    with jax.enable_x64(x64):
        assert_pass_matches_reference(
            cuda_fire_pass, fire_pass, cells, chem, jax.random.PRNGKey(6), scene="fire", batched=True
        )
