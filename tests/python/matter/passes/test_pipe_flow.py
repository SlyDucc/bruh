"""Check closed parcel cycles through a filled bend and its gas return path (ADR 0020)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields

from evolutionary_neural_networks.matter.passes.fluid import initial_pipe_flow, pipe_flow_pass

pytestmark = pytest.mark.xdist_group("passes")


def _pipe(chem):
    # The liquid must pass under the divider and the displaced gas must pass over it.
    layout = {(x, y, z): "rock" for x in range(1, 7) for y in range(1, 7) for z in range(1, 7)}
    path = [(1, y, 3) for y in range(5, 0, -1)] + [(x, 1, 3) for x in range(2, 7)]
    path += [(6, y, 3) for y in range(2, 7)] + [(x, 6, 3) for x in range(5, 0, -1)]
    for i, pos in enumerate(path):
        layout[pos] = "water" if i < 10 else "air"
    cells = _cells_with_fields(chem, 8, layout)
    tag = np.zeros((8, 8, 8), np.uint8)
    for i, pos in enumerate(path, 1):
        tag[pos] = i
    return cells.replace(
        age=jnp.array(tag),
        burn=jnp.array(tag + 1),
        charge=jnp.array(-tag.astype(np.int8)),
        temp=jnp.array(tag + 20, jnp.bfloat16),
        light=jnp.array(tag, cells.light.dtype),
    ), path


def _run(cells, chem, ticks):
    def step(pair, _):
        result = pipe_flow_pass(pair[0], chem, pair[1])
        return result, result

    return jax.lax.scan(step, (cells, initial_pipe_flow(cells)), None, length=ticks)[1]


def _same(a, b):
    for left, right in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_pipe_levels_and_conserves_every_parcel(chem, spacing):
    cells, path = _pipe(chem)
    model = chem.replace(names=tuple(map(str, range(len(chem.names)))), cell_size_m=jnp.float32(spacing))
    run = jax.jit(lambda c: _run(c, model, 320))
    history = run(cells)
    _same(history, run(cells))
    out, flow = jax.device_get(history)
    assert 0 < flow.displacement[0, 0, 3, 1, 3] < 1
    assert flow.velocity_m_s[0, 1, 1, 1, 3] < 0 < flow.velocity_m_s[0, 1, 6, 1, 3]
    assert flow.velocity_m_s[0, 0, 3, 6, 3] < 0
    shifts = np.flatnonzero(out.age[:, 3, 1, 3] != np.r_[cells.age[3, 1, 3], out.age[:-1, 3, 1, 3]])
    assert len(shifts) == 2 and shifts[-1] < 64
    expected = jax.device_get(cells)
    for t in range(320):
        if t in shifts:
            # After the first shift the two new interface cells still lie on the same ring.
            fields = {}
            for name in ("material", "temp", "charge", "age", "burn"):
                field = getattr(expected, name).copy()
                coords = tuple(zip(*path, strict=True))
                field[coords] = np.roll(field[coords], 1)
                fields[name] = field
            expected = expected.replace(**fields)
        _same(jax.tree.map(lambda a, tick=t: a[tick], out), expected)
    assert out.material[-1, 6, 3, 3] == chem.names.index("water")
    assert out.material[-1, 1, 4, 3] == chem.names.index("air")
    assert not flow.velocity_m_s[-256:].any()
    assert not flow.displacement[-256:].any()


def test_breach_and_blocked_return_under_vmap(chem):
    cells, _ = _pipe(chem)
    rock = chem.names.index("rock")
    closed = cells.replace(material=cells.material.at[3, 1, 3].set(rock))
    sealed = cells.replace(material=cells.material.at[3, 6, 3].set(rock))
    batch = jax.tree.map(lambda *a: jnp.stack(a), closed, sealed, cells)
    out, flow = jax.jit(jax.vmap(lambda c: _run(c, chem, 64)))(batch)
    for initial, history in zip(jax.tree.leaves(batch), jax.tree.leaves(out), strict=True):
        np.testing.assert_array_equal(history[:2], np.broadcast_to(initial[:2, None], history[:2].shape))
    assert not flow.velocity_m_s[:2].any()
    assert not flow.displacement[:2].any()
    assert out.material[2, -1, 6, 3, 3] == chem.names.index("water")


def test_gate_reopens_in_both_directions(chem):
    cells, _ = _pipe(chem)
    gate = (3, 1, 3)
    closed = cells.replace(material=cells.material.at[gate].set(chem.names.index("rock")))
    advance = jax.jit(lambda c, f: pipe_flow_pass(c, chem, f))
    stopped, rest = advance(closed, initial_pipe_flow(cells))
    _same(stopped, closed)
    opened = stopped.replace(material=stopped.material.at[gate].set(cells.material[gate]))
    _, flow = advance(opened, rest)
    speed = flow.velocity_m_s[0, *gate]
    assert speed > 0
    reflected = jax.tree.map(lambda a: jnp.flip(a, axis=0).swapaxes(0, 2), opened)
    _, reverse = advance(reflected, rest)
    assert reverse.velocity_m_s[2, 3, 1, 3] == pytest.approx(-float(speed))
    _, blocked = advance(closed, flow)
    _same(blocked, rest)


def test_slow_pipe_does_not_block_independent_pipe(chem):
    cells, _ = _pipe(chem)
    water, oil = chem.names.index("water"), chem.names.index("oil")
    first = jnp.where(cells.material[:, :, 3] == water, oil, cells.material[:, :, 3])
    cells = cells.replace(material=cells.material.at[:, :, 1].set(first))
    model = chem.replace(viscosity=chem.viscosity.at[oil].set(1e9))
    out, flow = _run(cells, model, 64)
    assert out.material[-1, 6, 3, 3] == water
    np.testing.assert_array_equal(out.material[-1, :, :, 1], first)
    assert 0 < flow.velocity_m_s[0, 0, 3, 1, 1] < 1e-5
    assert np.all(np.diff(flow.displacement[:, 0, 3, 1, 1]) > 0)


def test_small_timestep_accumulates_acceleration_until_transport(chem):
    cells, _ = _pipe(chem)
    # Shorten the inviscid channel so the first transfer fits in a short scan at microsecond timesteps.
    model = chem.replace(cell_size_m=jnp.float32(1e-8), viscosity=jnp.zeros_like(chem.viscosity))

    def run(dt):
        return _run(cells, model.replace(tick_s=dt), 64)

    simulate = jax.jit(run)
    fine, flow = simulate(jnp.float32(2e-6))
    coarse, _ = simulate(jnp.float32(4e-6))
    speed = flow.velocity_m_s[:, 0, 3, 1, 3]
    assert 0 < speed[0] < 1e-5 < speed[1]
    water = chem.names.index("water")

    def arrival(history):
        return np.flatnonzero(history.material[:, 6, 2, 3] == water)[0] + 1

    assert abs(arrival(fine) - 2 * arrival(coarse)) <= 1


def test_simultaneous_transfers_keep_separate_payloads(chem):
    cells, _ = _pipe(chem)
    material = cells.material.at[:, :, 1].set(cells.material[:, :, 3])
    age = cells.age.at[:, :, 1].set(cells.age[:, :, 3] + 50)
    pair = cells.replace(material=material, age=age)
    out, _ = _run(pair, chem, 64)
    assert out.material[-1, 6, 3, 1] == chem.names.index("water")
    np.testing.assert_array_equal(out.material[:, :, :, 1], out.material[:, :, :, 3])
    np.testing.assert_array_equal(out.age[:, :, :, 1], out.age[:, :, :, 3] + 50)
