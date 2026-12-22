"""Check hydrostatics, buoyancy and whole-cell transport in the ADR 0020 column model."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields

from evolutionary_neural_networks.matter.fluids.column import column_flow_pass, initial_column_flow

pytestmark = pytest.mark.xdist_group("passes")


def _run(cells, chem, ticks):
    def step(pair, _):
        result = column_flow_pass(pair[0], chem, pair[1])
        return result, result

    start = cells, initial_column_flow(cells, chem)
    return jax.lax.scan(step, start, None, length=ticks)[1]


def _same_tree(left, right):
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(a, b)


def _assert_stationary(initial, history):
    for before, sequence in zip(jax.tree.leaves(initial), jax.tree.leaves(history), strict=True):
        np.testing.assert_array_equal(sequence, np.broadcast_to(before, sequence.shape))


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_pressure_and_rest(chem, spacing):
    chem = chem.replace(cell_size_m=jnp.float32(spacing))
    pool = {(x, y, z): "water" for x in range(1, 4) for y in range(1, 4) for z in range(1, 7)}
    cells = _cells_with_fields(chem, 8, {**pool, (6, 1, 4): "water", (6, 2, 4): "rock"})
    start = initial_column_flow(cells, chem)
    pressure = start.pressure_pa[2, :, 2]
    np.testing.assert_allclose(pressure[1:4] - pressure[2:5], 1000 * 9.81 * spacing, atol=0.001)
    assert pressure[4] > 0
    assert start.pressure_pa[6, 1, 4] == pytest.approx(1000 * 9.81 * spacing)
    history = jax.jit(lambda c: _run(c, chem, 256))(cells)
    _assert_stationary((cells, start), history)


def test_buoyancy_and_replay(chem):
    low, high = (2, 1, 2), (2, 2, 2)
    cells = _cells_with_fields(chem, 8, {low: "oil", high: "water"}, {high: 40, (3, 1, 2): 100}, {high: 7})
    cells = cells.replace(
        charge=cells.charge.at[high].set(-2), age=cells.age.at[high].set(13), light=cells.light.at[high].set(1)
    )
    renamed = chem.replace(names=tuple(str(i) for i in range(len(chem.names))))
    run = jax.jit(jax.vmap(lambda c: _run(c, renamed, 64)))
    batch = jax.tree.map(lambda a: jnp.stack([a, a]), cells)
    history = run(batch)
    _same_tree(history, run(batch))
    _same_tree(jax.tree.map(lambda a: a[0], history), jax.tree.map(lambda a: a[1], history))
    out, flow = jax.tree.map(lambda a: a[0], history)
    assert -1 < flow.displacement[0, 2, 1, 2] < 0
    assert out.material[0, *high] == cells.material[high]
    assert out.material[-1, *low] == cells.material[high]
    assert out.temp[-1, 3, 6, 2] == 100
    for name in ("material", "temp", "charge", "burn", "age"):
        field = np.asarray(getattr(out, name))
        before = np.asarray(getattr(cells, name))
        expected = np.broadcast_to(np.sort(before, axis=1), field.shape)
        np.testing.assert_array_equal(np.sort(field, axis=2), expected)
        np.testing.assert_array_equal(
            field[:, *low], np.where(out.material[:, *low] == cells.material[high], before[high], before[low])
        )
    for name in ("light", "odor", "sound"):
        field = getattr(out, name)
        np.testing.assert_array_equal(field, np.broadcast_to(getattr(cells, name), field.shape))


def test_competing_faces_and_closed_wall(chem):
    cells = _cells_with_fields(chem, 8, {(2, 2, 2): "oil", (2, 3, 2): "water", (2, 4, 2): "rock"})
    flow = initial_column_flow(cells, chem)
    flow = flow.replace(
        displacement=flow.displacement.at[2, 1:4, 2].set(-0.9999), velocity_m_s=flow.velocity_m_s.at[2, 1:4, 2].set(-20)
    )
    out, after = column_flow_pass(cells, chem, flow)
    np.testing.assert_array_equal(out.material[2, 1:5, 2], cells.material[2, jnp.array([2, 1, 3, 4]), 2])
    _same_tree(after, initial_column_flow(out, chem))


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_velocity_and_viscous_drag(chem, spacing):
    chem = chem.replace(cell_size_m=jnp.float32(spacing))
    cells = _cells_with_fields(chem, 8, {(2, 2, 2): "water"})
    face = (2, 1, 2)
    start = initial_column_flow(cells, chem)
    water = chem.names.index("water")
    inviscid = chem.replace(viscosity=jnp.zeros_like(chem.viscosity))
    thick = chem.replace(viscosity=chem.viscosity.at[water].set(5))
    _, free = column_flow_pass(cells, inviscid, start)
    _, damped = column_flow_pass(cells, thick, start)
    expected = -9.81 * (1 - 1.2 / 1000) * float(chem.tick_s)
    assert free.velocity_m_s[face] == pytest.approx(expected, abs=1e-5)
    assert free.displacement[face] == pytest.approx(expected * float(chem.tick_s) / spacing)
    assert free.velocity_m_s[face] < damped.velocity_m_s[face] < 0


def test_thermal_buoyancy_in_sealed_gas_pockets(chem):
    # A full rock floor separates a uniform steam pocket from two layers of air.
    layout = {(x, y, z): "steam" if y < 4 else "rock" for x in range(1, 7) for y in range(1, 5) for z in range(1, 7)}
    warm = (2, 5, 2)
    cells = _cells_with_fields(chem, 8, layout, {warm: 100}, {warm: 7})
    cells = cells.replace(charge=cells.charge.at[warm].set(-3), age=cells.age.at[warm].set(19))
    uniform = cells.replace(temp=cells.temp.at[warm].set(20))
    run = jax.jit(lambda c: _run(c, chem, 32))
    control = run(uniform)
    _assert_stationary((uniform, initial_column_flow(uniform, chem)), control)

    out, flow = run(cells)
    assert flow.velocity_m_s[0, *warm] < 0
    assert flow.pressure_pa[0, *warm] < control[1].pressure_pa[0, *warm]
    _same_tree(jax.tree.map(lambda a: a[:, :, :5], flow), jax.tree.map(lambda a: a[:, :, :5], control[1]))
    rose = np.asarray(out.temp[:, 2, 6, 2]) == 100
    assert not rose[0] and rose[-1]
    for name in ("material", "temp", "charge", "burn", "age"):
        before = np.asarray(getattr(cells, name))
        expected = np.broadcast_to(before, (len(rose), *before.shape)).copy()
        expected[rose, 2, 5:7, 2] = before[2, 5:7, 2][::-1]
        np.testing.assert_array_equal(getattr(out, name), expected)


def test_density_inversion_settles_for_256_ticks(chem):
    low, high = (2, 1, 2), (2, 2, 2)
    cells = _cells_with_fields(chem, 8, {low: "oil", high: "water"})
    history = jax.jit(lambda c: _run(c, chem, 288))(cells)
    exchanged = np.flatnonzero(history[0].material[:, *low] == cells.material[high])
    assert exchanged.size and exchanged[0] + 256 < 288
    first = exchanged[0]
    assert history[0].material[first, *high] == cells.material[low]
    settled = jax.tree.map(lambda a: a[first], history[0])
    after = jax.tree.map(lambda a: a[first : first + 257], history)
    _assert_stationary((settled, initial_column_flow(settled, chem)), after)


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_viscosity_delays_first_exchange(chem, spacing):
    water = chem.names.index("water")
    cells = _cells_with_fields(chem, 8, {(2, 2, 2): "water"})

    def first_exchange(viscosity):
        model = chem.replace(cell_size_m=jnp.float32(spacing), viscosity=chem.viscosity.at[water].set(viscosity))
        out, _ = _run(cells, model, 32)
        moved = np.flatnonzero(out.material[:, 2, 1, 2] == water)
        assert moved.size
        return moved[0] + 1

    assert first_exchange(0.001) < first_exchange(500.0)
