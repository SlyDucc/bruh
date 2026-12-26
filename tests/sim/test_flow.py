"""Check native fluid state and batching without a reference checkout."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim.cells import Config, effective_density, initial_cells
from sim.chemistry import compile_catalog
from sim.fluids import column_flow_pass, initial_column_flow
from sim.fluids.flow import enable_flow, refresh_flow
from sim.fluids.pressure import project_velocity


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def test_air_density_for_finite_bfloat16_temperatures_with_nan_checks(chem):
    air = chem.names.index("air")
    temperatures = np.arange(1 << 16, dtype=np.uint16).view(jnp.bfloat16)
    temp = temperatures[np.isfinite(temperatures)]
    material = jnp.full(temp.shape, air, jnp.uint8)
    with jax.debug_nans(True):
        actual = effective_density(chem, material, jnp.asarray(temp))

    kelvin = np.maximum(temp.astype(np.float32), np.float32(-200.0)) + np.float32(273.15)
    expected = np.float32(chem.density[air]) * (np.float32(293.15) / kelvin)
    np.testing.assert_array_equal(actual, expected)


def test_edits_and_reload_are_independent(chem):
    cells = initial_cells(Config(6, 12, 6), chem).replace(moisture=None, dig_progress=None)
    material = cells.material.at[2, 1:11, 2].set(chem.names.index("water")).at[2, 3, 2].set(chem.names.index("rock"))
    cells = cells.replace(material=material)
    empty = jnp.zeros_like(material, bool)
    assert refresh_flow(cells, chem, empty) is cells
    initial = jax.jit(lambda c: enable_flow(c, chem)).lower(cells)
    assert "sim_ticks" in initial.as_text()
    loaded = initial.compile()(cells)
    assert enable_flow(loaded, chem) is loaded
    state = loaded.replace(
        pressure_pa=jnp.full_like(loaded.pressure_pa, -1),
        velocity_m_s=jnp.ones_like(loaded.velocity_m_s),
        displacement=jnp.ones_like(loaded.displacement),
        exchange_m_s=jnp.ones_like(loaded.exchange_m_s),
        exchange_displacement=jnp.ones_like(loaded.exchange_displacement),
    )

    def refresh(changed, reload):
        return refresh_flow(state, chem, changed, reload=reload)

    edits = empty.at[0, 6, 4].set(True)
    loads = empty.at[2, 9, 2].set(True)
    batch = jax.jit(jax.vmap(refresh))(jnp.stack((edits, empty)), jnp.stack((empty, loads)))
    np.testing.assert_array_equal(batch.pressure_pa[0], state.pressure_pa)
    expected = state.pressure_pa.at[2, 4:10, 2].set(loaded.pressure_pa[2, 4:10, 2])
    np.testing.assert_array_equal(batch.pressure_pa[1], expected)
    np.testing.assert_array_equal(refresh_flow(state, chem, loads).pressure_pa, expected)
    for field in (batch.velocity_m_s, batch.displacement):
        np.testing.assert_array_equal(field[1], 1)
        assert field[0, 0, -1, 6, 4] == 0
        assert np.count_nonzero(field[0] == 0) == 6
    for field in (batch.exchange_m_s, batch.exchange_displacement):
        np.testing.assert_array_equal(field[1], 1)
        np.testing.assert_array_equal(field[0, 0, 5:7, 4], 0)
        assert np.count_nonzero(field[0] == 0) == 2


def test_column_preserves_independent_motion(chem):
    cells = initial_cells(Config(6, 6, 6), chem)
    water = chem.names.index("water")
    cells = cells.replace(material=cells.material.at[2, 2, 2].set(water))
    state = enable_flow(cells, chem)
    state = state.replace(exchange_m_s=jnp.ones_like(state.exchange_m_s))

    def exchange(c):
        history = initial_column_flow(c, chem)
        history = history.replace(displacement=history.displacement.at[2, 1, 2].set(-1))
        return column_flow_pass(c, chem, history)

    lowered = jax.jit(exchange).lower(state)
    assert lowered.as_text().count("sim_ticks") == 2
    result, history = lowered.compile()(state)
    assert result.material[2, 1, 2] == water
    np.testing.assert_array_equal(result.pressure_pa, state.pressure_pa)
    np.testing.assert_array_equal(result.exchange_m_s, state.exchange_m_s)
    np.testing.assert_array_equal(history.pressure_pa, initial_column_flow(result, chem).pressure_pa)
    assert history.displacement[2, 1, 2] == 0


@pytest.mark.parametrize("worlds", [7, 8])
def test_traced_pressure_count_keeps_rounding(chem, worlds):
    """A traced count must carry the same correction as the native loop across the 4,096-value boundary."""
    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(327)
    velocity = jnp.asarray(rng.uniform(-2, 2, size=(worlds, 3, *grid)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(-100, 100, size=(worlds, *grid)), jnp.float32)
    counts = jnp.array([2, 4, 16, 4, 2, 16, 4, 16], jnp.int32)[:worlds]

    def solve(v, p, count):
        return project_velocity(cells, chem, v, p, count)

    dynamic = jax.jit(jax.vmap(solve)).lower(velocity, pressure, counts)
    assert "sim_ticks" in dynamic.as_text()
    actual = dynamic.compile()(velocity, pressure, counts)
    static = jax.jit(jax.vmap(solve, (0, 0, None)), static_argnums=2)
    for count in (2, 4, 16):
        expected = static(velocity, pressure, count)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a[counts == count].view(jnp.uint32), b[counts == count].view(jnp.uint32))


def _check_projection_batch(solve, inputs, axes, *, native=True):
    """Compare a vectorized solve with independent one-world solves, including both outputs."""

    def individual(*args):
        size = next(len(x) for x, axis in zip(args, axes, strict=True) if axis == 0)

        def one(i):
            return solve(*(x if axis is None else x[i] for x, axis in zip(args, axes, strict=True)))

        return jax.lax.map(one, jnp.arange(size))

    batch = jax.jit(jax.vmap(solve, axes)).lower(*inputs)
    assert ("@sim_ticks" in batch.as_text()) == native
    actual = batch.compile()(*inputs)
    expected = jax.jit(individual)(*inputs)
    for together, single in zip(actual, expected, strict=True):
        assert np.isfinite(together).all()
        np.testing.assert_array_equal(together.view(jnp.uint32), single.view(jnp.uint32))
    return actual


@pytest.mark.parametrize("iterations", [0, 1, 2, 4, 16])
@pytest.mark.parametrize("fixed_grid", [False, True])
def test_project_velocity(chem, iterations, fixed_grid):
    cells = initial_cells(Config(10, 8, 6), chem)
    materials = [chem.names.index(name) for name in ("air", "water", "steam", "oil", "rock")]
    layout = np.random.default_rng(85).choice(materials, size=cells.material.shape)
    cells = cells.replace(material=jnp.asarray(layout, jnp.uint8))
    rng = np.random.default_rng(244)
    shape = cells.material.shape
    velocity = jnp.asarray(rng.uniform(-1, 1, size=(2, 3, *shape)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(0, 200, size=(2, *shape)), jnp.float32)
    thresholds = jnp.asarray(rng.uniform(0, 1, size=velocity.shape), jnp.float32)

    def project(c, v, p, cap):
        return project_velocity(cells if fixed_grid else c, chem, v, p, iterations, interface_pa=cap)

    args = cells, velocity, pressure, thresholds
    speed, gauge = _check_projection_batch(project, args, (None, 0, 0, 0), native=iterations > 0)
    rock = layout == chem.names.index("rock")
    assert not np.any(np.asarray(speed)[:, :, rock])
    assert not np.any(np.asarray(gauge)[:, rock])
    assert np.any(np.asarray(speed))


@pytest.mark.parametrize("interface", [False, True])
def test_shared_pressure_faces(chem, interface):
    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(237)
    velocity = jnp.asarray(rng.uniform(-2, 2, size=(3, *grid)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(-100, 100, size=(4, *grid)), jnp.float32)
    threshold = jnp.asarray(rng.uniform(0, 1, size=velocity.shape), jnp.float32)

    def solve(c, v, p, cap):
        return project_velocity(c, chem, v, p, 16, interface_pa=cap if interface else None)

    args = cells, velocity, pressure, threshold
    _check_projection_batch(solve, args, (None, None, 0, None))


@pytest.mark.parametrize("worlds", [7, 8])
@pytest.mark.parametrize("iterations", [0, 1, 2, 4, 16, None])
def test_pressure_batch_rounding(chem, worlds, iterations):
    """Check both sides of the former 4,096-cell rounding boundary."""
    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(901)
    velocities = jnp.asarray(rng.uniform(-2, 2, size=(worlds, 3, *grid)), jnp.float32)
    pressures = jnp.asarray(rng.uniform(0, 100, size=(worlds, *grid)), jnp.float32)

    def solve(c, v, p, count):
        return project_velocity(c, chem, v, p, count if iterations is None else iterations)

    counts = jnp.array([0, 1, 2, 4, 16, 7, 8, 3], jnp.int32)[:worlds]
    inputs = cells, velocities, pressures, counts
    _check_projection_batch(solve, inputs, (None, 0, 0, 0), native=iterations != 0)


@pytest.mark.parametrize("vary_tick", [True, False])
def test_projection_catalog_batch(chem, vary_tick):
    """A different tick changes each pressure solve. An unrelated catalog entry leaves the solve shared."""
    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(191)
    velocity = jnp.asarray(rng.uniform(-2, 2, size=(3, *grid)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(0, 100, size=grid), jnp.float32)

    def project(c, v, p, value):
        catalog = chem.replace(tick_s=value) if vary_tick else chem.replace(heat_speedup=value)
        return project_velocity(c, catalog, v, p, 16)

    inputs = cells, velocity, pressure, jnp.linspace(0.01, 0.05, num=8, dtype=jnp.float32)
    _, pressure = _check_projection_batch(project, inputs, (None, None, None, 0))
    assert np.array_equal(pressure[0], pressure[-1]) != vary_tick
