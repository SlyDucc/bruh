"""Check how vmap over keys affects the first fluid projection."""

import jax
import jax.numpy as jnp
import numpy as np

from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog
from sim.fluids.flow import enable_flow, flow_pass


def _inputs():
    chem = compile_catalog()
    cells = enable_flow(initial_cells(Config(8, 8, 8), chem), chem)
    rng = np.random.default_rng(2147)
    velocity = rng.uniform(-2, 2, size=cells.velocity_m_s.shape)
    cells = cells.replace(velocity_m_s=jnp.asarray(velocity, jnp.float32))
    keys = jax.random.split(jax.random.key(191), 8)
    return chem, cells, keys


def test_shared_pressure_before_transport():
    """The first solve still has 512 pressures when eight keys share one world."""
    chem, cells, keys = _inputs()

    def advance(c, key):
        return flow_pass(c, chem, key, 0)

    together = jax.jit(jax.vmap(advance, (None, 0))).lower(cells, keys)
    assert together.as_text().count("@sim_ticks") == 1
    actual = together.compile()(cells, keys)
    separate = jax.jit(lambda c, ks: jax.lax.map(lambda k: advance(c, k), ks))(cells, keys)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(separate), strict=True):
        np.testing.assert_array_equal(a, b)


def test_per_world_catalog_preserves_pressure_batch():
    """Eight worlds still have 4096 pressures when the adapter dispatches one catalog at a time."""
    chem, cells, keys = _inputs()
    batch = jax.tree.map(lambda a: jnp.broadcast_to(a, (8, *a.shape)), cells)

    def pressure(c, key, dt):
        return flow_pass(c, chem.replace(tick_s=dt), key, 0).pressure_pa

    shared = jax.jit(jax.vmap(pressure, (0, 0, None)))(batch, keys, chem.tick_s)
    separate = jax.jit(jax.vmap(pressure))(batch, keys, jnp.broadcast_to(chem.tick_s, (8,)))
    np.testing.assert_array_equal(separate, shared)
