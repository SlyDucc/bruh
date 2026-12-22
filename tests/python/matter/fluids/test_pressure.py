"""Check closed-region pressure correction and face velocities for ADR 0020."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.fluids.pressure import project_velocity

pytestmark = pytest.mark.xdist_group("passes")


def _filled(chem, layout):
    rock = {(x, y, z): "rock" for x in range(1, 7) for y in range(1, 7) for z in range(1, 7)}
    cells = _cells_with_fields(chem, 8, {**rock, **layout})
    return cells, jnp.zeros((3, 8, 8, 8)), jnp.zeros((8, 8, 8))


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_gravity_builds_hydrostatic_pressure(chem, spacing):
    cells, rest, zero = _filled(chem, {(2, y, 2): "water" for y in range(1, 7)})
    model = chem.replace(cell_size_m=jnp.float32(spacing))
    gravity = rest.at[1].set(-9.81 * model.tick_s)
    velocity, pressure = project_velocity(cells, model, gravity, zero, 128)
    np.testing.assert_allclose(velocity, 0, atol=1e-5)
    np.testing.assert_allclose(-np.diff(pressure[2, 1:7, 2]), 1000 * 9.81 * spacing, rtol=1e-5)


def test_pressure_reaches_around_bend_and_stays_in_its_pocket(chem):
    bend = [(1, 3, 2), (1, 2, 2), (1, 1, 2), (2, 1, 2), (3, 1, 2), (3, 2, 2), (3, 3, 2)]
    layout = {pos: "water" for pos in bend}
    layout.update({(x, y, 4): "air" for x, y, _ in bend})
    cells, rest, zero = _filled(chem, layout)
    predicted = rest.at[1, 1, 2, 2].set(-1)

    def tick(pressure, _):
        velocity, updated = project_velocity(cells, chem, predicted, pressure, 4)
        return updated, (velocity, updated)

    def run(initial):
        return jax.lax.scan(tick, initial, None, length=48)[1]

    velocities, pressures = jax.jit(run)(zero)
    assert 0 < velocities[0, 0, 1, 1, 2] < 1
    assert pressures[0, 3, 3, 2] == 0
    assert pressures[-1, 3, 3, 2] > 0
    np.testing.assert_allclose(velocities[-1], 0, atol=1e-5)
    np.testing.assert_array_equal(pressures[:, :, :, 3:], 0)
    np.testing.assert_array_equal(velocities[:, :, :, :, 3:], 0)
    _, single = project_velocity(cells, chem, predicted, zero, 192)
    np.testing.assert_allclose(pressures[-1], single, atol=1e-4)


def test_circulation_survives_projection_and_pressure_offsets(chem):
    cells, rest, zero = _filled(chem, {(x, 2, z): "air" for x in (2, 3) for z in (2, 3)})
    loop = rest.at[0, 2, 2, 2].set(1).at[2, 3, 2, 2].set(1).at[0, 2, 2, 3].set(-1).at[2, 2, 2, 2].set(-1)

    def run(reference):
        return project_velocity(cells, chem, loop, zero + reference, 12)[0]

    velocities = jax.jit(jax.vmap(run))(jnp.array([0.0, 128.0]))
    np.testing.assert_array_equal(velocities, jnp.stack([loop, loop]))


def test_half_cell_inertia_and_shell(chem):
    cells, rest, zero = _filled(chem, {(1, 1, 1): "water", (2, 1, 1): "air", (0, 1, 1): "water"})
    cells = cells.replace(temp=cells.temp.at[2, 1, 1].set(100))
    predicted = rest.at[0, 0:2, 1, 1].set(1)
    velocity, pressure = project_velocity(cells, chem, predicted, zero, 20)
    rho = 0.5 * (1000 + 1.2 * 293.15 / 373.15)
    np.testing.assert_allclose(velocity, 0, atol=1e-5)
    assert pressure[0, 1, 1] == 0
    assert pressure[2, 1, 1] - pressure[1, 1, 1] == pytest.approx(
        float(rho * chem.cell_size_m / chem.tick_s), abs=0.001
    )


def test_zero_duration_preserves_open_face_history(chem):
    cells, rest, zero = _filled(chem, {(1, 1, 1): "water", (2, 1, 1): "water"})
    open_face = rest.at[0, 1, 1, 1].set(1)
    pressure = zero.at[1, 1, 1].set(5)
    model = chem.replace(tick_s=jnp.float32(0))
    velocity, updated = project_velocity(cells, model, open_face.at[0, 2, 1, 1].set(1), pressure, 8)
    np.testing.assert_array_equal(velocity, open_face)
    np.testing.assert_array_equal(updated, pressure)


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_coupled_mixed_column_settles_and_ignores_names(chem, spacing):
    layout = {(2, y, 2): "water" if y <= 3 else "air" for y in range(1, 7)}
    cells, rest, zero = _filled(chem, layout)
    model = chem.replace(cell_size_m=jnp.float32(spacing))

    def run(catalog):
        def tick(history, _):
            velocity, pressure = history
            predicted = velocity.at[1].add(-9.81 * catalog.tick_s)
            updated = project_velocity(cells, catalog, predicted, pressure, 8)
            return updated, updated

        return jax.lax.scan(tick, (rest, zero), None, length=128)[1]

    velocities, pressures = run(model)
    renamed = model.replace(names=tuple(map(str, range(len(model.names)))))
    other_velocity, other_pressure = run(renamed)
    np.testing.assert_array_equal(velocities, other_velocity)
    np.testing.assert_array_equal(pressures, other_pressure)
    assert np.max(np.abs(velocities[0])) > 1e-3
    np.testing.assert_allclose(velocities[-64:], 0, atol=1e-5)
    vertical = np.asarray(velocities[-64:, 1, 2, :, 2])
    net_m3_s = np.diff(vertical, axis=1) * spacing**2
    np.testing.assert_allclose(net_m3_s, 0, atol=1e-5 * spacing**2)
    density = np.array([1000, 1000, 500.6, 1.2, 1.2])
    drop = -np.diff(pressures[-1, 2, 1:7, 2])
    np.testing.assert_allclose(drop, density * 9.81 * spacing, atol=0.001)


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_eight_meter_mixed_column_reaches_rest(chem, spacing):
    length = int(8 / spacing)
    model = chem.replace(cell_size_m=jnp.float32(spacing))
    cells = initial_cells(Config(4, length + 2, 4, cell_size_m=spacing), model)
    material = cells.material.at[1:-1, 1:-1, 1:-1].set(model.names.index("rock"))
    material = material.at[1, 1 : length // 2 + 1, 1].set(model.names.index("water"))
    material = material.at[1, length // 2 + 1 : -1, 1].set(model.names.index("air"))
    cells = cells.replace(material=material, temp=jnp.full_like(cells.temp, 20))
    gravity = jnp.zeros((3, *material.shape)).at[1].set(-9.81 * model.tick_s)
    solve = jax.jit(lambda c, v, p, n: project_velocity(c, model, v, p, n))
    velocity, _ = solve(cells, gravity, jnp.zeros(material.shape), jnp.int32(16384))
    np.testing.assert_allclose(velocity, 0, atol=1e-5)
    net_m3_s = np.diff(velocity[1, 1, :, 1]) * spacing**2
    np.testing.assert_allclose(net_m3_s, 0, atol=1e-5 * spacing**2)
