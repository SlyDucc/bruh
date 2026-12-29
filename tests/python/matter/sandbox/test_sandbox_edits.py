"""Contract tests for headless sandbox edits: paint, erase, box, heat, charge, batch, shell safety."""

from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest
import torch
from _sandbox_core_helpers import (
    SIZE,
    _bf16,
    _brush_cells,
    _empty_id,
    _id,
    _modified,
)
from _scene_assertions import assert_record_equal

from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.sim_adapter.flow import enable_flow
from evolutionary_neural_networks.tensors import as_numpy
from evolutionary_neural_networks.viewer.sandbox.scene_io import (
    MAX_BRUSH_RADIUS,
    TEMP_MAX,
    TEMP_MIN,
    apply_edit,
    edits,
)

pytestmark = pytest.mark.xdist_group("passes")


def test_apply_edit_paint_resets_fields_and_keep_temp(chem: Chemistry) -> None:
    assert MAX_BRUSH_RADIUS == 8
    assert TEMP_MIN == -200.0 and TEMP_MAX == 2000.0
    rock = _id(chem, "rock")
    center = (3, 3, 3)
    tagged = dict(temps={center: 123.0}, charges={center: 55}, burns={center: 9}, ages={center: 7})
    # Paint r=0: one voxel, temp reset to start temp, counters zeroed.
    base = _modified(chem, **tagged)
    snap = deepcopy(base)
    out = apply_edit(base, {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock}, chem)
    assert_record_equal(base, snap)
    assert int(out.material[center]) == rock
    assert float(out.temp[center]) == _bf16(float(chem.start_temp[rock]))
    assert int(out.age[center]) == 0 and int(out.burn[center]) == 0 and int(out.charge[center]) == 0
    assert int(out.material[2, 3, 3]) == int(base.material[2, 3, 3])

    # Paint keep_temp: temp kept, age/burn/charge still reset.
    out = apply_edit(base, {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock, "keep_temp": True}, chem)
    assert_record_equal(base, snap)
    assert float(out.temp[center]) == _bf16(123.0)
    assert int(out.age[center]) == 0 and int(out.burn[center]) == 0 and int(out.charge[center]) == 0


def test_apply_edit_paint_cube_and_sphere_brush_footprints(chem: Chemistry) -> None:
    clay = _id(chem, "clay")
    center = (3, 3, 3)
    # Cube and sphere footprints for r=0..3 match the exact cell sets.
    for shape_name in ("cube", "sphere"):
        for radius in (0, 1, 2, 3):
            cells = _modified(chem)
            snap = deepcopy(cells)
            edit = {
                "op": "paint",
                "x": center[0],
                "y": center[1],
                "z": center[2],
                "material": clay,
                "brush_size": radius,
                "brush_shape": shape_name,
            }
            out = apply_edit(cells, edit, chem)
            assert_record_equal(cells, snap)
            expected = np.array(as_numpy(snap.material))
            brush = _brush_cells(center, radius, shape_name, SIZE, include_shell=False)
            for cell in brush:
                expected[cell] = clay
            np.testing.assert_array_equal(as_numpy(out.material), expected)
            for cell in brush:
                assert float(out.temp[cell]) == _bf16(float(chem.start_temp[clay]))
    # Spot-check the sphere-versus-cube corner difference at r=2.
    out = apply_edit(
        _modified(chem),
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": clay, "brush_size": 2, "brush_shape": "sphere"},
        chem,
    )
    assert int(out.material[5, 3, 3]) == clay and int(out.material[4, 4, 4]) == clay
    assert int(out.material[5, 4, 3]) != clay and int(out.material[5, 5, 3]) != clay


def test_apply_edit_erase_sphere_brush_returns_to_empty(chem: Chemistry) -> None:
    """Erase with a sphere brush returns cells to the empty material."""
    water, empty_id = _id(chem, "water"), _empty_id(chem)
    center = (3, 3, 3)
    # Erase with a sphere brush returns cells to the empty material.
    filled = _modified(
        chem,
        materials={(x, y, z): "water" for x in (2, 3, 4) for y in (2, 3, 4) for z in (2, 3, 4)},
        temps={center: 90.0},
        burns={center: 4},
        ages={center: 6},
        charges={center: -3},
    )
    snap = deepcopy(filled)
    out = apply_edit(
        filled,
        {"op": "erase", "x": 3, "y": 3, "z": 3, "brush_size": 1, "brush_shape": "sphere"},
        chem,
    )
    assert_record_equal(filled, snap)
    brush = _brush_cells(center, 1, "sphere", SIZE, include_shell=False)
    for cell in brush:
        assert int(out.material[cell]) == empty_id
    assert float(out.temp[center]) == _bf16(float(chem.start_temp[empty_id]))
    assert int(out.age[center]) == 0 and int(out.burn[center]) == 0 and int(out.charge[center]) == 0
    assert int(out.material[2, 2, 2]) == water


def test_apply_edit_box_volume_and_empty_material(chem: Chemistry) -> None:
    rock, empty_id = _id(chem, "rock"), _empty_id(chem)
    # Box fills the inclusive volume, corner order does not matter.
    for corners in (((2, 2, 2), (4, 5, 3)), ((4, 5, 3), (2, 2, 2))):
        cells = _modified(chem)
        snap = deepcopy(cells)
        (x0, y0, z0), (x1, y1, z1) = corners
        edit = {"op": "box", "x0": x0, "y0": y0, "z0": z0, "x1": x1, "y1": y1, "z1": z1, "material": rock}
        out = apply_edit(cells, edit, chem)
        assert_record_equal(cells, snap)
        expected = np.array(as_numpy(snap.material))
        expected[2:5, 2:6, 2:4] = rock
        np.testing.assert_array_equal(as_numpy(out.material), expected)
    # Box with material None (or omitted) erases the volume to empty.
    cells = _modified(chem, materials={(3, 3, 3): "rock"})
    out = apply_edit(
        cells,
        {"op": "box", "x0": 2, "y0": 2, "z0": 2, "x1": 4, "y1": 4, "z1": 4, "material": None},
        chem,
    )
    assert int(out.material[3, 3, 3]) == empty_id
    out = apply_edit(cells, {"op": "box", "x0": 3, "y0": 3, "z0": 3, "x1": 3, "y1": 3, "z1": 3}, chem)
    assert int(out.material[3, 3, 3]) == empty_id


def test_apply_edit_heat_set_delta_clamp_and_brush(chem: Chemistry) -> None:
    center = (3, 3, 3)
    tagged = dict(temps={center: 123.0}, charges={center: 55}, burns={center: 9}, ages={center: 7})
    # Heat: set and delta forms, clamping, and no other field changes.
    base = _modified(chem, **tagged)
    snap = deepcopy(base)
    out = apply_edit(base, {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 150.0}, chem)
    assert_record_equal(base, snap)
    assert float(out.temp[center]) == _bf16(150.0)
    assert int(out.material[center]) == int(base.material[center])
    assert int(out.charge[center]) == 55 and int(out.burn[center]) == 9 and int(out.age[center]) == 7
    out = apply_edit(out, {"op": "heat", "x": 3, "y": 3, "z": 3, "delta_temp": 30.0}, chem)
    assert float(out.temp[center]) == _bf16(180.0)
    out = apply_edit(base, {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 9999.0}, chem)
    assert float(out.temp[center]) == _bf16(TEMP_MAX)
    out = apply_edit(base, {"op": "heat", "x": 3, "y": 3, "z": 3, "delta_temp": -9999.0}, chem)
    assert float(out.temp[center]) == _bf16(TEMP_MIN)
    out = apply_edit(
        base,
        {"op": "heat", "x": 3, "y": 3, "z": 3, "brush_size": 1, "brush_shape": "cube", "temp": 77.0},
        chem,
    )
    for cell in _brush_cells(center, 1, "cube", SIZE, include_shell=False):
        assert float(out.temp[cell]) == _bf16(77.0)


def test_apply_edit_charge_set_clamp_and_brush(chem: Chemistry) -> None:
    center = (3, 3, 3)
    tagged = dict(temps={center: 123.0}, charges={center: 55}, burns={center: 9}, ages={center: 7})
    # Charge: set form, clamping to int8 range, no other field changes.
    base = _modified(chem, **tagged)
    snap = deepcopy(base)
    out = apply_edit(base, {"op": "charge", "x": 3, "y": 3, "z": 3, "charge": 42}, chem)
    assert_record_equal(base, snap)
    assert int(out.charge[center]) == 42
    assert float(out.temp[center]) == _bf16(123.0)
    assert int(out.burn[center]) == 9 and int(out.age[center]) == 7
    out = apply_edit(base, {"op": "charge", "x": 3, "y": 3, "z": 3, "charge": 999}, chem)
    assert int(out.charge[center]) == 127
    out = apply_edit(base, {"op": "charge", "x": 3, "y": 3, "z": 3, "charge": -999}, chem)
    assert int(out.charge[center]) == -127
    out = apply_edit(
        base,
        {"op": "charge", "x": 3, "y": 3, "z": 3, "charge": -5, "brush_size": 1, "brush_shape": "sphere"},
        chem,
    )
    for cell in _brush_cells(center, 1, "sphere", SIZE, include_shell=False):
        assert int(out.charge[cell]) == -5


def test_apply_edit_batch_matches_sequential_and_applies_512(chem: Chemistry) -> None:
    rock = _id(chem, "rock")
    center = (3, 3, 3)
    # Batch applies sub-edits sequentially, exactly like one by one.
    cells = _modified(chem)
    snap = deepcopy(cells)
    sub = [
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock},
        {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 150.0},
        {"op": "charge", "x": 4, "y": 3, "z": 3, "charge": 12},
    ]
    batched = apply_edit(cells, {"op": "batch", "edits": sub}, chem)
    assert_record_equal(cells, snap)
    sequential = cells
    for edit in sub:
        sequential = apply_edit(sequential, edit, chem)
    assert_record_equal(batched, sequential)
    full = [{"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock} for _ in range(512)]
    out = apply_edit(cells, {"op": "batch", "edits": full}, chem)
    assert int(out.material[center]) == rock


def test_apply_edit_shell_guard_default_and_include_shell(chem: Chemistry) -> None:
    """The outer shell is never modified unless include_shell is True."""
    rock = _id(chem, "rock")
    # Shell guard: default edits skip shell cells, include_shell reaches them.
    cells = _modified(chem)
    snap = deepcopy(cells)
    out = apply_edit(
        cells,
        {"op": "paint", "x": 1, "y": 3, "z": 3, "material": rock, "brush_size": 1, "brush_shape": "cube"},
        chem,
    )
    expected = np.array(as_numpy(snap.material))
    for cell in _brush_cells((1, 3, 3), 1, "cube", SIZE, include_shell=False):
        expected[cell] = rock
    np.testing.assert_array_equal(as_numpy(out.material), expected)
    assert int(out.material[0, 3, 3]) == int(cells.material[0, 3, 3])
    out = apply_edit(
        cells,
        {
            "op": "paint",
            "x": 1,
            "y": 3,
            "z": 3,
            "material": rock,
            "brush_size": 1,
            "brush_shape": "cube",
            "include_shell": True,
        },
        chem,
    )
    assert int(out.material[0, 3, 3]) == rock
    out = apply_edit(cells, {"op": "paint", "x": 0, "y": 3, "z": 3, "material": rock}, chem)
    np.testing.assert_array_equal(as_numpy(out.material), as_numpy(snap.material))
    out = apply_edit(
        cells,
        {"op": "paint", "x": 0, "y": 3, "z": 3, "material": rock, "include_shell": True},
        chem,
    )
    assert int(out.material[0, 3, 3]) == rock
    out = apply_edit(
        cells,
        {"op": "box", "x0": 0, "y0": 3, "z0": 3, "x1": 2, "y1": 3, "z1": 3, "material": rock},
        chem,
    )
    assert int(out.material[0, 3, 3]) == int(cells.material[0, 3, 3]) and int(out.material[1, 3, 3]) == rock
    out = apply_edit(cells, {"op": "heat", "x": 0, "y": 3, "z": 3, "temp": 500.0}, chem)
    assert float(out.temp[0, 3, 3]) == float(cells.temp[0, 3, 3])
    assert_record_equal(cells, snap)


def test_apply_edit_rejects_invalid_edits(chem: Chemistry) -> None:
    """Every bad op, type, coordinate, material, brush, heat, charge, or batch input raises ValueError."""
    rock = _id(chem, "rock")
    # ValueError cases: bad op, types, coordinates, material, brush,
    # heat temp selection and finiteness, charge, and batch limits.
    cells = _modified(chem)
    snap = deepcopy(cells)
    bad_edits = [
        {"op": "smear", "x": 3, "y": 3, "z": 3},
        {"x": 3, "y": 3, "z": 3, "material": rock},
        {"op": 3, "x": 3, "y": 3, "z": 3, "material": rock},
        {"op": "paint", "x": 3, "y": 3, "z": 3},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": -1},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": len(chem.names)},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": 1.5},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": "rock"},
        {"op": "paint", "x": -1, "y": 3, "z": 3, "material": rock},
        {"op": "paint", "x": SIZE, "y": 3, "z": 3, "material": rock},
        {"op": "paint", "x": 3, "y": 99, "z": 3, "material": rock},
        {"op": "paint", "x": 3.5, "y": 3, "z": 3, "material": rock},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock, "brush_size": -1},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock, "brush_size": MAX_BRUSH_RADIUS + 1},
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock, "brush_shape": "ball"},
        {"op": "erase", "x": 3, "y": 3, "z": -1},
        {"op": "box", "x0": 1, "y0": 1, "z0": 1, "x1": SIZE, "y1": 2, "z1": 2, "material": rock},
        {"op": "box", "x0": 1, "y0": 1, "z0": 1, "y1": 2, "z1": 2, "material": rock},
        {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 100.0, "delta_temp": 10.0},
        {"op": "heat", "x": 3, "y": 3, "z": 3},
        {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": float("inf")},
        {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": float("nan")},
        {"op": "heat", "x": 3, "y": 3, "z": 3, "delta_temp": float("inf")},
        {"op": "charge", "x": 3, "y": 3, "z": 3},
        {"op": "charge", "x": 3, "y": 3, "z": 3, "charge": 1.5},
        {"op": "batch", "edits": []},
        {"op": "batch", "edits": [{"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock}] * 513},
        {"op": "batch", "edits": [{"op": "batch", "edits": [{"op": "erase", "x": 3, "y": 3, "z": 3}]}]},
        {"op": "batch", "edits": [{"op": "paint", "x": 99, "y": 3, "z": 3, "material": rock}]},
    ]
    for bad in bad_edits:
        with pytest.raises(ValueError):
            apply_edit(cells, bad, chem)
        assert_record_equal(cells, snap)
    with pytest.raises(ValueError):
        apply_edit(cells, "paint", chem)


def test_edit_workspace_uploads_once_and_preserves_sequential_bfloat16(chem: Chemistry, monkeypatch) -> None:
    base = _modified(chem, temps={(3, 3, 3): 20.0})
    subs = [{"op": "heat", "x": 3, "y": 3, "z": 3, "delta_temp": 0.1} for _ in range(37)]
    expected = base
    for sub in subs:
        expected = apply_edit(expected, sub, chem)

    finishes = []
    original_finish = edits._finish_cells

    def record_finish(cells, arrays):
        finishes.append(set(arrays))
        return original_finish(cells, arrays)

    monkeypatch.setattr(edits, "_finish_cells", record_finish)
    actual = apply_edit(base, {"op": "batch", "edits": subs}, chem)
    assert_record_equal(actual, expected)
    assert finishes == [{"temp"}]
    for item in fields(base):
        field = item.name
        if field != "temp":
            assert getattr(actual, field) is getattr(base, field), field


def test_single_field_edits_share_untouched_arrays(chem: Chemistry) -> None:
    base = _modified(chem)
    for edit, touched in (
        ({"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 80.0}, "temp"),
        ({"op": "charge", "x": 3, "y": 3, "z": 3, "charge": 4}, "charge"),
    ):
        out = apply_edit(base, edit, chem)
        for item in fields(base):
            field = item.name
            if field not in (touched, "light", "odor", "sound"):
                assert getattr(out, field) is getattr(base, field), (touched, field)


@pytest.mark.parametrize("edit", [{"op": "paint", "x": 3, "y": 3, "z": 3}, {"op": "heat", "x": 3, "y": 3, "z": 3}])
def test_an_edit_stops_the_flow_around_it(chem: Chemistry, edit: dict) -> None:
    cells = enable_flow(_modified(chem), chem)
    cells = cells.replace(
        velocity_m_s=torch.ones_like(cells.velocity_m_s), dig_progress=torch.full_like(cells.dig_progress, 2)
    )
    change = {"material": _id(chem, "rock")} if edit["op"] == "paint" else {"temp": 500.0}
    out = apply_edit(cells, edit | change, chem)
    assert int(out.dig_progress[3, 3, 3]) == (0 if edit["op"] == "paint" else 2)
    assert not out.velocity_m_s[:, 3, 3, 3].any() and float(out.velocity_m_s[0, 2, 3, 3]) == 0
    assert (out.velocity_m_s[:, 6, 6, 6] == 1).all()


def test_box_over_the_whole_grid_keeps_the_shell(chem: Chemistry) -> None:
    corners = {f"{axis}{end}": end * (SIZE - 1) for axis in "xyz" for end in (0, 1)}
    cells = _modified(chem)
    out = as_numpy(apply_edit(cells, {"op": "box", "material": _id(chem, "clay"), **corners}, chem).material)
    inside = (slice(1, -1),) * 3
    assert np.all(out[inside] == _id(chem, "clay"))
    out[inside] = as_numpy(cells.material)[inside]
    np.testing.assert_array_equal(out, as_numpy(cells.material))
