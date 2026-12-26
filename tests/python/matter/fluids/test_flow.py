"""Exercise the integrated ADR 0020 solver through the physics tick and scene boundaries."""

import io
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _cells_move_helpers import _cells_with_fields

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.fluids.flow import enable_flow, refresh_flow
from evolutionary_neural_networks.matter.physics.heat import heat_pass
from evolutionary_neural_networks.matter.physics.move import move_pass
from evolutionary_neural_networks.matter.sandbox import Scene, apply_edit, empty_bodies, load_scene, save_scene
from evolutionary_neural_networks.matter.step import run_tick, run_ticks
from sim import native

_cycles = native.reference_function("fluids.flow", "_cycles")
_transport = native.reference_function("fluids.flow", "_transport")

pytestmark = pytest.mark.xdist_group("passes")


def _pipe(chem, high=5):
    layout = {(x, y, z): "rock" for x in range(1, 7) for y in range(1, 7) for z in range(1, 7)}
    for x in range(1, 7):
        layout[x, 1, 3] = "water"
        layout[x, 6, 3] = "air"
    for y in range(2, 6):
        layout[1, y, 3] = "water" if y <= high else "air"
        layout[6, y, 3] = "air"
    return _cells_with_fields(chem, 8, layout)


def _tag(cells):
    tag = jnp.zeros_like(cells.material).at[1:-1, 1:-1, 1:-1].set(jnp.arange(216, dtype=jnp.uint8).reshape(6, 6, 6))
    return cells.replace(age=tag, charge=tag.view(jnp.int8), burn=255 - tag, light=tag.astype(cells.light.dtype))


def _same(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(a, b)


def _conserved(before, history):
    tags = history.age[:, 1:-1, 1:-1, 1:-1].reshape(len(history.age), -1)
    np.testing.assert_array_equal(np.sort(tags), np.broadcast_to(np.arange(216), tags.shape))
    for name in ("material", "temp", "charge", "burn"):
        field = np.asarray(getattr(before, name))[1:-1, 1:-1, 1:-1].ravel()
        actual = getattr(history, name)[:, 1:-1, 1:-1, 1:-1].reshape(tags.shape)
        np.testing.assert_array_equal(actual, field[tags])
    for name in ("light", "odor", "sound"):
        actual = getattr(history, name)
        np.testing.assert_array_equal(actual, np.broadcast_to(getattr(before, name), actual.shape))
    coords = np.array(np.unravel_index(np.argsort(np.vstack((np.arange(216), tags)), axis=1), (6, 6, 6)))
    assert np.max(np.abs(np.diff(coords, axis=1)).sum(axis=0)) <= 1


def _cases(chem):
    pool = {(x, y, z): "water" for x in range(1, 7) for y in range(1, 3) for z in range(1, 7)}
    slope = {(x, y, z): "rock" for x in range(1, 7) for y in range(1, 7 - x) for z in range(1, 7)}
    slope[2, 5, 3] = "water"
    divider = {(x, y, z): "steam" if z < 3 else "rock" for x in range(1, 7) for y in range(1, 7) for z in range(1, 4)}
    well = {(x, y, z): "rock" for x in range(1, 4) for y in range(1, 3) for z in range(1, 4)}
    well[2, 1, 2], well[2, 2, 2] = "oil", "water"
    closed = _pipe(chem)
    rock = chem.names.index("rock")
    channel = closed.replace(material=closed.material.at[4:7, 1, 3].set(chem.names.index("air")))
    return [
        _cells_with_fields(chem, 8, pool),
        _cells_with_fields(chem, 8, {(2, 1, 2): "water"}),
        _pipe(chem),
        _pipe(chem, 4),
        closed.replace(material=closed.material.at[3, 1, 3].set(rock)),
        closed.replace(material=closed.material.at[3, 6, 3].set(rock)),
        _cells_with_fields(chem, 8, well),
        _cells_with_fields(chem, 8, divider),
        _cells_with_fields(chem, 8, divider, {(3, 1, 5): 100}),
        _cells_with_fields(chem, 8, slope),
        _cells_with_fields(chem, 8, slope),
        channel,
    ]


def _simulate(batch, model, viscosity):
    def run(cells, mu):
        chem = model.replace(viscosity=mu)

        def step(c, t):
            after = run_tick(c, chem, jax.random.PRNGKey(11), t, passes=(move_pass,))
            return after, after

        return jax.lax.scan(step, enable_flow(cells, chem), jnp.arange(320))[1]

    return jax.jit(jax.vmap(run))(batch, viscosity)


@pytest.mark.slow
@pytest.mark.parametrize("spacing", [0.125, 0.25])
def test_integrated_flow(chem, spacing):
    cases = [_tag(c) for c in _cases(chem)]
    batch = jax.tree.map(lambda *a: jnp.stack(a), *cases)
    water = chem.names.index("water")
    model = chem.replace(cell_size_m=jnp.float32(spacing))
    viscosity = jnp.stack([chem.viscosity] * len(cases)).at[10, water].set(500)
    out = jax.device_get(_simulate(batch, model, viscosity))
    renamed = model.replace(names=tuple(map(str, range(len(model.names)))))
    _same(out, _simulate(batch, renamed, viscosity))
    for i, case in enumerate(cases):
        _conserved(case, jax.tree.map(lambda a, index=i: a[index], out))
    for i in (0, 1, 4, 5, 7):
        np.testing.assert_array_equal(out.age[i], np.broadcast_to(cases[i].age, out.age[i].shape))
    for i in (0, 1, 7):
        np.testing.assert_array_equal(out.velocity_m_s[i], 0)
    for i in (2, 3):
        assert out.material[i, -1, 6, 2, 3] == water
        heights = (out.material[i, -1, [1, 6], :, 3] == water).sum(axis=1)
        assert abs(int(heights[0]) - int(heights[1])) <= 1
        np.testing.assert_array_equal(out.age[i, -256:], np.broadcast_to(out.age[i, -1], out.age[i, -256:].shape))
        np.testing.assert_array_equal(out.velocity_m_s[i, -128:], 0)
    assert out.material[6, -1, 2, 2, 2] == chem.names.index("oil")
    assert np.any(out.temp[8, :, 1:7, 6, 4:7] == 100)
    np.testing.assert_array_equal(out.pressure_pa[7, :, :, :, :3], out.pressure_pa[8, :, :, :, :3])

    def arrival(i):
        return np.flatnonzero((out.material[i, :, :, 1, :] == water).any(axis=(1, 2)))[0]

    assert arrival(9) < arrival(10)
    np.testing.assert_array_equal(out.material[11, -1, 1:7, 1, 3], water)


def test_pressure_refresh_crosses_scan_iterations_and_stops_at_rock(chem):
    layout = {(x, y, 2): "water" for x in (2, 3) for y in range(1, 16)}
    layout[3, 3, 2] = "rock"
    cells = _cells_with_fields(chem, 18, layout)
    loaded = enable_flow(cells, chem)
    # Distinguish untouched pressure from a column rebuilt all the way to the floor.
    previous = loaded.replace(pressure_pa=jnp.full_like(loaded.pressure_pa, -1))
    changed = jnp.zeros_like(cells.material, bool).at[2:4, 15, 2].set(True)
    refreshed = jax.jit(lambda c, mask: refresh_flow(c, chem, mask))(previous, changed)
    expected = previous.pressure_pa.at[2, 1:16, 2].set(loaded.pressure_pa[2, 1:16, 2])
    expected = expected.at[3, 4:16, 2].set(loaded.pressure_pa[3, 4:16, 2])
    np.testing.assert_array_equal(refreshed.pressure_pa, expected)


def test_cycle_selection():
    # A branch feeds one ring, while a second incomplete path ends at a wall.
    target = jnp.array([1, 2, 3, 0, 1, 4, 7, 7, 9, 8])
    np.testing.assert_array_equal(_cycles(target, jnp.arange(10)), [3, 0, 1, 2, 4, 5, 6, 7, 9, 8])


def _archive(cells, chem, tick):
    scene = Scene(cells, empty_bodies(0, BodyConfig()), 11, tick, 0, (True,) + (False,) * 7, (1,) * 8, ())
    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    buf.seek(0)
    return buf


def test_gate_edit_and_resume_mid_flow(chem):
    water, rock = chem.names.index("water"), chem.names.index("rock")
    edit = dict(op="paint", x=3, y=1, z=3, material=rock)
    start = enable_flow(_tag(_pipe(chem)), chem)
    closed = apply_edit(start, edit, chem)
    advance = jax.jit(lambda c, t, n: run_ticks(c, chem, jax.random.PRNGKey(11), t, n, passes=(move_pass,)))
    stopped = advance(closed, 0, 64)
    np.testing.assert_array_equal(stopped.age, closed.age)
    opened = apply_edit(stopped, dict(edit, material=water), chem)
    moving = advance(opened, 64, 4)
    assert moving.velocity_m_s[0, 3, 1, 3] > 0
    assert 0 < moving.displacement[0, 3, 1, 3] < 1
    loaded = load_scene(_archive(moving, chem, 68), chem)
    _same(loaded.cells, moving)
    resumed = advance(loaded.cells, loaded.tick, 60)
    _same(resumed, advance(opened, 64, 64))
    assert resumed.material[6, 3, 3] == water
    reclosed = apply_edit(moving, edit, chem)
    for field in (reclosed.velocity_m_s, reclosed.displacement):
        np.testing.assert_array_equal(field[0, 2:4, 1, 3], 0)
    assert reclosed.pressure_pa[3, 1, 3] == 0

    # Erasing a gate leaves air in the breach, unlike opening the filled pipe above.
    layout = {(x, y, z): "rock" for x in range(1, 7) for y in range(1, 7) for z in range(1, 7)}
    layout[2, 4, 3] = "water"
    for y in range(1, 4):
        layout[3, y, 3] = "air"
    ledge = enable_flow(_cells_with_fields(chem, 8, layout), chem)
    stopped = advance(ledge, 0, 64)
    np.testing.assert_array_equal(stopped.material, ledge.material)
    breached = apply_edit(stopped, dict(op="erase", x=3, y=4, z=3), chem)
    drained = advance(breached, 64, 64)
    assert drained.material[3, 1, 3] == water
    assert int((drained.material == water).sum()) == 1


def test_old_scene_preserves_block_replay_unless_converted(chem):
    cells = _pipe(chem)
    with np.load(_archive(cells, chem, 0)) as archive:
        legacy = dict(archive)
    legacy["format_version"] = 1
    metadata = json.loads(legacy["meta_json"].tobytes())
    del metadata["fluid_flow"]
    legacy["meta_json"] = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **legacy)
    buf.seek(0)
    loaded = load_scene(buf, chem).cells
    _same(loaded, cells)
    args = chem, jax.random.PRNGKey(11), 0, 8
    _same(run_ticks(loaded, *args, passes=(move_pass,)), run_ticks(cells, *args, passes=(move_pass,)))
    buf.seek(0)
    _same(load_scene(buf, chem, fluid_flow=True).cells, enable_flow(cells, chem))


@pytest.mark.parametrize("select_rates", [False, True])
def test_skipped_flow_preserves_edits_for_the_final_refresh(chem, select_rates):
    site = (3, 2, 3)
    face = (0, *site)
    landing = (2, 2, 1)
    layout = {(1, 3, 1): "sand", (1, 2, 1): "bedrock"}
    cells = enable_flow(_cells_with_fields(chem, 6, layout), chem)
    cells = cells.replace(
        velocity_m_s=cells.velocity_m_s.at[face].set(12.5),
        displacement=cells.displacement.at[face].set(0.25),
    )

    def edit(state, model, _key, _phase):
        material = state.material.at[site].set(model.names.index("water"))
        # On tick two this removes sand that the first flow pass just moved onto the landing site.
        return state.replace(material=material.at[landing].set(model.names.index("air")))

    def advance(state, tick, rates):
        passes = (move_pass, edit, move_pass)
        return run_tick(state, chem, jax.random.key(9), tick, passes, rates, select_rates=select_rates)

    rates = (2, 1, 3)
    traced_tick = jax.jit(lambda state, tick: advance(state, tick, rates))
    traced_rates = jax.jit(advance)
    for tick in (1, 2, 3, 6):
        expected = advance(cells, tick, rates)
        if tick in (1, 2):
            assert expected.pressure_pa[site] > cells.pressure_pa[site]
            assert expected.velocity_m_s[face] == expected.displacement[face] == 0
        _same(traced_tick(cells, jnp.int32(tick)), expected)
        _same(traced_rates(cells, jnp.int32(tick), jnp.int32(rates)), expected)


def test_freezing_invalidates_faces_but_preserves_distant_motion(chem):
    model = chem.replace(heat_speedup=jnp.float32(0))
    cells = enable_flow(_cells_with_fields(chem, 8, {(3, 3, 3): "water"}, {(3, 3, 3): -10}), model)
    cells = cells.replace(
        velocity_m_s=jnp.ones_like(cells.velocity_m_s), displacement=jnp.full_like(cells.displacement, 0.5)
    )
    after = run_tick(cells, model, jax.random.PRNGKey(0), 0, passes=(heat_pass,))
    assert after.material[3, 3, 3] == model.names.index("ice")
    assert after.pressure_pa[3, 3, 3] == 0
    for field in (after.velocity_m_s, after.displacement):
        np.testing.assert_array_equal(field[:, 3, 3, 3], 0)
        assert field[0, 2, 3, 3] == field[1, 3, 2, 3] == field[2, 3, 3, 2] == 0
        assert field[0, 1, 1, 1] > 0


def test_scene_rejects_missing_motion(chem):
    with np.load(_archive(enable_flow(_pipe(chem), chem), chem, 0)) as saved:
        stored = dict(saved)
    del stored["displacement"]
    buf = io.BytesIO()
    np.savez(buf, **stored)
    buf.seek(0)
    with pytest.raises(ValueError, match="displacement"):
        load_scene(buf, chem)


def test_transport_carries_parcels_in_the_flow_direction(chem):
    # Positive displacement points toward the next cell, and negative displacement toward the previous one.
    cells = _pipe(chem)
    ids = jnp.arange(cells.material.size, dtype=jnp.int32).reshape(cells.material.shape)
    pending = jnp.zeros((3, *ids.shape))
    pending = pending.at[0, 1, 1, 1].set(1).at[2, 2, 1, 1].set(1).at[0, 1, 1, 2].set(-1).at[2, 1, 1, 1].set(-1)
    still = jnp.zeros(ids.shape, bool)
    spill = jnp.zeros(pending.shape, bool)
    moved, changed = _transport(cells.replace(charge=ids), pending, spill, still, jax.random.PRNGKey(0))
    ring = [(1, 1, 1), (2, 1, 1), (2, 1, 2), (1, 1, 2)]
    expected = ids
    for source, target in zip(ring, ring[1:] + ring[:1], strict=True):
        expected = expected.at[target].set(ids[source])
    np.testing.assert_array_equal(moved.charge, expected)
    np.testing.assert_array_equal(changed, expected != ids)
