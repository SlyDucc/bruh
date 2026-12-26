"""Check that each fluid world evolves independently of its batch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog
from sim.fluids.flow import enable_flow, flow_pass
from sim.fluids.pressure import project_velocity


def _inputs():
    chem = compile_catalog()
    cells = enable_flow(initial_cells(Config(8, 8, 8), chem), chem)
    rng = np.random.default_rng(2147)
    velocity = rng.uniform(-2, 2, size=cells.velocity_m_s.shape)
    cells = cells.replace(velocity_m_s=jnp.asarray(velocity, jnp.float32))
    keys = jax.random.split(jax.random.key(191), 8)
    return chem, cells, keys


@pytest.mark.parametrize("shared", [True, False])
def test_flow_is_independent_of_batch(shared):
    """Shared and explicitly stacked inputs must match running one key at a time."""
    chem, cells, keys = _inputs()

    def advance(c, key):
        return flow_pass(c, chem, key, 0)

    inputs = cells if shared else jax.tree.map(lambda a: jnp.broadcast_to(a, (len(keys), *a.shape)), cells)
    together = jax.jit(jax.vmap(advance, (None if shared else 0, 0))).lower(inputs, keys)
    assert together.as_text().count("@sim_ticks") == 1
    actual = together.compile()(inputs, keys)
    separate = jax.jit(lambda c, ks: jax.lax.map(lambda k: advance(c, k), ks))(cells, keys)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(separate), strict=True):
        np.testing.assert_array_equal(a, b)


def test_per_world_catalog_preserves_pressure_batch():
    """Passing the same time step once per world leaves the pressure unchanged."""
    chem, cells, keys = _inputs()
    batch = jax.tree.map(lambda a: jnp.broadcast_to(a, (8, *a.shape)), cells)

    def pressure(c, key, dt):
        return flow_pass(c, chem.replace(tick_s=dt), key, 0).pressure_pa

    shared = jax.jit(jax.vmap(pressure, (0, 0, None)))(batch, keys, chem.tick_s)
    separate = jax.jit(jax.vmap(pressure))(batch, keys, jnp.broadcast_to(chem.tick_s, (8,)))
    np.testing.assert_array_equal(separate, shared)


@pytest.mark.parametrize("interface", [False, True])
def test_single_projection_in_batch_matches_individual_solves(interface):
    """One pressure sweep gives the same result for static and traced counts on each world."""
    chem, cells, keys = _inputs()
    rng = np.random.default_rng(901)
    shape = (len(keys), *cells.velocity_m_s.shape)
    velocity = jnp.asarray(rng.uniform(-2, 2, size=shape), jnp.float32)
    pressure = jnp.asarray(rng.uniform(0, 100, size=(len(keys), *cells.pressure_pa.shape)), jnp.float32)
    threshold = jnp.asarray(rng.uniform(0, 1, size=shape), jnp.float32)

    def project(c, v, p, cap, count=1):
        return project_velocity(c, chem, v, p, count, interface_pa=cap if interface else None)

    def individual(c, inputs):
        return jax.lax.map(lambda args: project(c, *args), inputs)

    inputs = velocity, pressure, threshold
    separate = jax.jit(individual)(cells, inputs)
    together = jax.jit(jax.vmap(project, (None, 0, 0, 0)))(cells, *inputs)
    counts = jnp.ones(len(keys), jnp.int32)
    traced = jax.jit(jax.vmap(project, (None, 0, 0, 0, 0)))(cells, *inputs, counts)
    for result in (together, traced):
        for field, expected in zip(result, separate, strict=True):
            np.testing.assert_array_equal(field.view(jnp.uint32), expected.view(jnp.uint32))
