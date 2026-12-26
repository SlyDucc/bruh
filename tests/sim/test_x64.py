"""Check JAX default draws at a float32 probability threshold."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog
from sim.chemistry.fire import fire_pass


@pytest.mark.parametrize("x64", [False, True])
def test_ignition_at_rounded_draw(x64):
    with jax.enable_x64(x64):
        chem = compile_catalog()
        wood = chem.names.index("wood")
        cells = initial_cells(Config(4, 4, 4), chem)
        cells = cells.replace(material=jnp.full_like(cells.material, wood), temp=jnp.full_like(cells.temp, 350))
        key = jax.random.key(0)
        draws = jax.random.uniform(key, cells.material.shape)
        chance = draws[0, 0, 0].astype(jnp.float32)
        assert bool(draws[0, 0, 0] < chance) == x64
        chem = chem.replace(flammability=chem.flammability.at[wood].set(chance))
        run = jax.jit(lambda c, k: fire_pass(c, chem, k, 0)).lower(cells, key)
        assert "sim_ticks" in run.as_text()
        result = run.compile()(cells, key)
        np.testing.assert_array_equal(result.burn > 0, draws < chance)
