"""Contract tests for the headless sandbox core (brief 230 slice 1).

Pinned API (brief 230 section 1.1 AS AMENDED by mail 232 amendments 2, 3, and 6):

- ``apply_edit(cells, edit, chem) -> Cells`` is pure, shell-safe by default, and raises ``ValueError`` on bad op,
  types, coordinates, material, or brush. Ops: paint, erase, box, heat, charge, batch (1..512 sub-edits, no nesting).
- ``ray_pick_voxel(origin, direction, material, empty_mask, *, show_shell=False, cut=None, hidden_mask=None,
  plane=None)`` walks exact Amanatides and Woo DDA. Amendment 2 adds ``plane`` (axis, index): a ray reaching the
  plane cell before any pickable voxel returns that cell with ``kind="plane"`` (attach places into it); nearer
  voxel hits still win; out-of-grid and shell cells are never returned. Amendment 3: a ray entering the cut
  boundary before any hit returns the first cell past the cut with ``kind="cut"``. Normal voxel hits carry
  ``kind="voxel"``. Every hit dict has keys x, y, z, normal, adjacent, kind.
- ``inspect_cell``, ``agent_vision_mask`` (via ``senses._LOS_IDX`` on this base), ``decode_action_logits``
  (actions.py order: 0 turn, 1 move_forward, 2 move_side, 3 jump_climb, 4 aim_pitch, 5 aim_yaw, 6 signal,
  7..12 interact over none/eat/pick_up/place/dig/push), ``Scene``/``save_scene``/``load_scene`` (npz remap by name,
  bfloat16 bits), ``empty_bodies``, ``step_scene_ticks`` (see `_step_scene_canonical`).
"""

import dataclasses
import io
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter import sandbox
from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.sandbox import (
    MAX_BRUSH_RADIUS,
    TEMP_MAX,
    TEMP_MIN,
    Scene,
    agent_vision_mask,
    apply_edit,
    decode_action_logits,
    empty_bodies,
    inspect_cell,
    load_scene,
    ray_pick_voxel,
    save_scene,
    step_scene_ticks,
)
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
SIZE = 8
CELLS_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")
BODIES_FIELDS = (
    "pos",
    "facing",
    "energy",
    "health",
    "body_temp",
    "grounded",
    "inv_mat",
    "inv_temp",
    "inv_age",
    "inv_burn",
    "inv_has",
    "alive",
)


@pytest.fixture(scope="module")
def chem(canonical_pass_jits) -> Chemistry:
    """Compiled catalog; setup warms replay (canonical pass jits) and vision paths (mail 369)."""
    catalog = compile_catalog(CATALOG_DIR)
    _step_scene_canonical(_mixed_scene(catalog), canonical_pass_jits, 2)
    agent_vision_mask(_modified(catalog, size=10), empty_bodies(2, BodyConfig()), catalog, BodyConfig(), 0)
    return catalog


PASS_NAMES = ("move", "support", "react", "heat", "fire", "charge", "life", "fields")


def _step_scene_canonical(scene, canonical_pass_jits, n_ticks: int):
    """Step `scene` via canonical pass jits, replicating `step_scene_ticks` filtering and `run_tick` rules."""
    key = scene.rng_key if scene.rng_key is not None else jax.random.PRNGKey(int(scene.seed))
    rates = [int(r) for r in scene.pass_rates] + [1] * len(PASS_NAMES)
    on = scene.pass_enabled
    enabled = [(n, rates[i]) for i, n in enumerate(PASS_NAMES) if i >= len(on) or on[i]]
    cells, start = scene.cells, int(scene.tick)
    for tick in range(start, start + n_ticks):
        for idx, (name, rate) in enumerate(enabled):
            if tick % rate == 0:
                key_i = jax.random.fold_in(key, jnp.asarray(tick * 16 + idx, jnp.int32))
                cells = canonical_pass_jits[name](cells, key_i, jnp.asarray((tick // rate) % 8, jnp.int32))
    return dataclasses.replace(scene, cells=cells, tick=start + n_ticks)


def _id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _empty_id(chem: Chemistry) -> int:
    """Return the first material id tagged empty in the catalog."""
    return int(np.argmax(np.array(chem.empty)))


def _bf16(value: float) -> float:
    """Return a float rounded through bfloat16, as cells store it."""
    return float(np.array(jnp.asarray(value, jnp.bfloat16), dtype=np.float32))


def _modified(
    chem: Chemistry,
    size: int = SIZE,
    materials: dict | None = None,
    temps: dict | None = None,
    charges: dict | None = None,
    burns: dict | None = None,
    ages: dict | None = None,
    lights: dict | None = None,
) -> object:
    """Return initial cells with named materials and fields placed."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in (materials or {}).items():
        material[coord] = _id(chem, name)
    temp = np.array(cells.temp, dtype=np.float32)
    for coord, value in (temps or {}).items():
        temp[coord] = value
    charge = np.zeros(material.shape, dtype=np.int8)
    for coord, value in (charges or {}).items():
        charge[coord] = value
    burn = np.zeros(material.shape, dtype=np.uint8)
    for coord, value in (burns or {}).items():
        burn[coord] = value
    age = np.zeros(material.shape, dtype=np.uint8)
    for coord, value in (ages or {}).items():
        age[coord] = value
    light = np.zeros(material.shape, dtype=np.float32)
    for coord, value in (lights or {}).items():
        light[coord] = value
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
        charge=jnp.asarray(charge, dtype=jnp.int8),
        burn=jnp.asarray(burn, dtype=jnp.uint8),
        age=jnp.asarray(age, dtype=jnp.uint8),
        light=jnp.asarray(light, dtype=jnp.bfloat16),
    )


def _snap(cells) -> dict:
    """Return numpy copies of every Cells field, for purity checks."""
    return {field: np.array(getattr(cells, field)) for field in CELLS_FIELDS}


def _assert_cells_bit_equal(left, right) -> None:
    """Assert every Cells field matches bit for bit, bfloat16 included."""
    for field in CELLS_FIELDS:
        a, b = getattr(left, field), getattr(right, field)
        assert a.shape == b.shape, field
        assert a.dtype == b.dtype, field
        if str(a.dtype) == "bfloat16":
            np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))
        else:
            np.testing.assert_array_equal(np.array(a), np.array(b))


def _assert_cells_unchanged(cells, snap: dict) -> None:
    """Assert cells still equals a snapshot taken before an edit."""
    for field in CELLS_FIELDS:
        np.testing.assert_array_equal(np.array(getattr(cells, field)), snap[field])


def _assert_bodies_bit_equal(left, right) -> None:
    """Assert every Bodies field matches bit for bit, bfloat16 included."""
    for field in BODIES_FIELDS:
        a, b = getattr(left, field), getattr(right, field)
        assert a.shape == b.shape, field
        assert a.dtype == b.dtype, field
        if str(a.dtype) == "bfloat16":
            np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))
        else:
            np.testing.assert_array_equal(np.array(a), np.array(b))


def _brush_cells(center: tuple, radius: int, shape_name: str, size: int, include_shell: bool) -> set:
    """Return the cell set a cube or sphere brush touches under the shell guard."""
    found = set()
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if shape_name == "sphere" and dx * dx + dy * dy + dz * dz > radius * radius:
                    continue
                cell = (center[0] + dx, center[1] + dy, center[2] + dz)
                if not all(0 <= c < size for c in cell):
                    continue
                if not include_shell and not all(1 <= c <= size - 2 for c in cell):
                    continue
                found.add(cell)
    return found


def _ray_grid(chem: Chemistry, size: int = SIZE, placements: dict | None = None):
    """Return a synthetic (material, empty_mask) pair for ray_pick_voxel."""
    material = np.full((size, size, size), _empty_id(chem), dtype=np.uint8)
    for coord, name in (placements or {}).items():
        material[coord] = _id(chem, name)
    return material, np.array(chem.empty)


def _assert_hit(hit, coord: tuple, normal: tuple, adjacent, kind: str) -> None:
    """Assert an exact ray hit: cell, face normal, adjacent cell, and kind."""
    assert hit is not None
    assert (hit["x"], hit["y"], hit["z"]) == coord
    assert tuple(hit["normal"]) == normal
    assert (None if hit["adjacent"] is None else tuple(hit["adjacent"])) == adjacent
    assert hit["kind"] == kind


def test_apply_edit_3d_paint_erase_box_heat_charge_batch_pure_and_shell_safe(chem: Chemistry) -> None:
    """All six ops, cube and sphere brushes r=0..3, shell guard, purity, ValueErrors.

    Paint resets temp to the material start temp (unless keep_temp),
    age, burn, and charge to zero. Erase and box with no material go
    to the empty material. Heat sets or adds temp clamped to
    [TEMP_MIN, TEMP_MAX] and touches nothing else. Charge sets
    charge clamped to [-127, 127] and touches nothing else. Batch
    applies 1..512 sub-edits in order with no nesting. The outer
    shell is never modified unless include_shell is True. No edit
    mutates its input Cells, and every bad input raises ValueError.
    """
    assert MAX_BRUSH_RADIUS == 8
    assert TEMP_MIN == -200.0 and TEMP_MAX == 2000.0
    rock, water, clay = _id(chem, "rock"), _id(chem, "water"), _id(chem, "clay")
    empty_id = _empty_id(chem)
    center = (3, 3, 3)
    tagged = dict(temps={center: 123.0}, charges={center: 55}, burns={center: 9}, ages={center: 7})

    # Paint r=0: one voxel, temp reset to start temp, counters zeroed.
    base = _modified(chem, **tagged)
    snap = _snap(base)
    out = apply_edit(base, {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock}, chem)
    _assert_cells_unchanged(base, snap)
    assert int(out.material[center]) == rock
    assert float(out.temp[center]) == _bf16(float(chem.start_temp[rock]))
    assert int(out.age[center]) == 0 and int(out.burn[center]) == 0 and int(out.charge[center]) == 0
    assert int(out.material[2, 3, 3]) == int(base.material[2, 3, 3])

    # Paint keep_temp: temp kept, age/burn/charge still reset.
    out = apply_edit(base, {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock, "keep_temp": True}, chem)
    _assert_cells_unchanged(base, snap)
    assert float(out.temp[center]) == _bf16(123.0)
    assert int(out.age[center]) == 0 and int(out.burn[center]) == 0 and int(out.charge[center]) == 0

    # Cube and sphere footprints for r=0..3 match the exact cell sets.
    for shape_name in ("cube", "sphere"):
        for radius in (0, 1, 2, 3):
            cells = _modified(chem)
            snap = _snap(cells)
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
            _assert_cells_unchanged(cells, snap)
            expected = np.array(snap["material"])
            brush = _brush_cells(center, radius, shape_name, SIZE, include_shell=False)
            for cell in brush:
                expected[cell] = clay
            np.testing.assert_array_equal(np.array(out.material), expected)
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

    # Erase with a sphere brush returns cells to the empty material.
    filled = _modified(
        chem,
        materials={(x, y, z): "water" for x in (2, 3, 4) for y in (2, 3, 4) for z in (2, 3, 4)},
        temps={center: 90.0},
        burns={center: 4},
        ages={center: 6},
        charges={center: -3},
    )
    snap = _snap(filled)
    out = apply_edit(
        filled,
        {"op": "erase", "x": 3, "y": 3, "z": 3, "brush_size": 1, "brush_shape": "sphere"},
        chem,
    )
    _assert_cells_unchanged(filled, snap)
    brush = _brush_cells(center, 1, "sphere", SIZE, include_shell=False)
    for cell in brush:
        assert int(out.material[cell]) == empty_id
    assert float(out.temp[center]) == _bf16(float(chem.start_temp[empty_id]))
    assert int(out.age[center]) == 0 and int(out.burn[center]) == 0 and int(out.charge[center]) == 0
    assert int(out.material[2, 2, 2]) == water

    # Box fills the inclusive volume, corner order does not matter.
    for corners in (((2, 2, 2), (4, 5, 3)), ((4, 5, 3), (2, 2, 2))):
        cells = _modified(chem)
        snap = _snap(cells)
        (x0, y0, z0), (x1, y1, z1) = corners
        edit = {"op": "box", "x0": x0, "y0": y0, "z0": z0, "x1": x1, "y1": y1, "z1": z1, "material": rock}
        out = apply_edit(cells, edit, chem)
        _assert_cells_unchanged(cells, snap)
        expected = np.array(snap["material"])
        expected[2:5, 2:6, 2:4] = rock
        np.testing.assert_array_equal(np.array(out.material), expected)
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

    # Heat: set and delta forms, clamping, and no other field changes.
    base = _modified(chem, **tagged)
    snap = _snap(base)
    out = apply_edit(base, {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 150.0}, chem)
    _assert_cells_unchanged(base, snap)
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

    # Charge: set form, clamping to int8 range, no other field changes.
    base = _modified(chem, **tagged)
    snap = _snap(base)
    out = apply_edit(base, {"op": "charge", "x": 3, "y": 3, "z": 3, "charge": 42}, chem)
    _assert_cells_unchanged(base, snap)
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

    # Batch applies sub-edits sequentially, exactly like one by one.
    cells = _modified(chem)
    snap = _snap(cells)
    sub = [
        {"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock},
        {"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 150.0},
        {"op": "charge", "x": 4, "y": 3, "z": 3, "charge": 12},
    ]
    batched = apply_edit(cells, {"op": "batch", "edits": sub}, chem)
    _assert_cells_unchanged(cells, snap)
    sequential = cells
    for edit in sub:
        sequential = apply_edit(sequential, edit, chem)
    _assert_cells_bit_equal(batched, sequential)
    full = [{"op": "paint", "x": 3, "y": 3, "z": 3, "material": rock} for _ in range(512)]
    out = apply_edit(cells, {"op": "batch", "edits": full}, chem)
    assert int(out.material[center]) == rock

    # Shell guard: default edits skip shell cells, include_shell reaches them.
    cells = _modified(chem)
    snap = _snap(cells)
    out = apply_edit(
        cells,
        {"op": "paint", "x": 1, "y": 3, "z": 3, "material": rock, "brush_size": 1, "brush_shape": "cube"},
        chem,
    )
    expected = np.array(snap["material"])
    for cell in _brush_cells((1, 3, 3), 1, "cube", SIZE, include_shell=False):
        expected[cell] = rock
    np.testing.assert_array_equal(np.array(out.material), expected)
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
    np.testing.assert_array_equal(np.array(out.material), snap["material"])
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
    _assert_cells_unchanged(cells, snap)

    # ValueError cases: bad op, types, coordinates, material, brush,
    # heat temp selection and finiteness, charge, and batch limits.
    cells = _modified(chem)
    snap = _snap(cells)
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
        _assert_cells_unchanged(cells, snap)
    with pytest.raises(ValueError):
        apply_edit(cells, "paint", chem)


def test_edit_workspace_uploads_once_and_preserves_sequential_bfloat16(chem: Chemistry, monkeypatch) -> None:
    """A batch finishes once, touches only edited fields, and rounds temp after every sub-edit."""
    base = _modified(chem, temps={(3, 3, 3): 20.0})
    subs = [{"op": "heat", "x": 3, "y": 3, "z": 3, "delta_temp": 0.1} for _ in range(37)]
    expected = base
    for sub in subs:
        expected = apply_edit(expected, sub, chem)

    finishes = []
    original_finish = sandbox._finish_cells

    def record_finish(cells, arrays):
        finishes.append(set(arrays))
        return original_finish(cells, arrays)

    monkeypatch.setattr(sandbox, "_finish_cells", record_finish)
    actual = apply_edit(base, {"op": "batch", "edits": subs}, chem)
    _assert_cells_bit_equal(actual, expected)
    assert finishes == [{"temp"}]
    for field in CELLS_FIELDS:
        if field != "temp":
            assert getattr(actual, field) is getattr(base, field), field


def test_single_field_edits_share_untouched_arrays(chem: Chemistry) -> None:
    """Heat and charge edits do not copy or replace the other four editable arrays."""
    base = _modified(chem)
    for edit, touched in (
        ({"op": "heat", "x": 3, "y": 3, "z": 3, "temp": 80.0}, "temp"),
        ({"op": "charge", "x": 3, "y": 3, "z": 3, "charge": 4}, "charge"),
    ):
        out = apply_edit(base, edit, chem)
        for field in CELLS_FIELDS:
            if field not in (touched, "light", "odor", "sound"):
                assert getattr(out, field) is getattr(base, field), (touched, field)


def test_ray_pick_voxel_all_six_faces_diagonal_cutaway_and_hidden_materials(chem: Chemistry) -> None:
    """Exact DDA hits on six faces, diagonal, cut, hidden, shell, miss, inside.

    Each face case pins the exact hit cell, the unit normal out of
    the entered face, and adjacent = hit + normal, all with
    kind="voxel". Clipped (cut) and hidden-material cells are
    passed through. Shell cells are pickable only with
    show_shell=True. A miss returns None. An origin inside a
    pickable cell gives normal (0, 0, 0) and adjacent None.
    """
    voxel = (4, 3, 3)
    material, empty_mask = _ray_grid(chem, placements={voxel: "rock"})
    faces = [
        ((10.0, 3.5, 3.5), (-1.0, 0.0, 0.0), (1, 0, 0), (5, 3, 3)),
        ((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), (-1, 0, 0), (3, 3, 3)),
        ((4.5, 10.0, 3.5), (0.0, -1.0, 0.0), (0, 1, 0), (4, 4, 3)),
        ((4.5, -2.0, 3.5), (0.0, 1.0, 0.0), (0, -1, 0), (4, 2, 3)),
        ((4.5, 3.5, 10.0), (0.0, 0.0, -1.0), (0, 0, 1), (4, 3, 4)),
        ((4.5, 3.5, -2.0), (0.0, 0.0, 1.0), (0, 0, -1), (4, 3, 2)),
    ]
    for origin, direction, normal, adjacent in faces:
        hit = ray_pick_voxel(origin, direction, material, empty_mask)
        _assert_hit(hit, voxel, normal, adjacent, "voxel")

    # Diagonal through air: enters (3, 3, 3) along +x after a y step.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock"})
    hit = ray_pick_voxel((0.5, 2.5, 3.5), (1.0, 0.25, 0.0), material, empty_mask)
    _assert_hit(hit, (3, 3, 3), (-1, 0, 0), (2, 3, 3), "voxel")

    # Cut clipping: the rock beyond the cut does not shadow the front rock.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock", (6, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, cut=(5, SIZE - 1, SIZE - 1))
    _assert_hit(hit, (3, 3, 3), (-1, 0, 0), (2, 3, 3), "voxel")

    # Hidden materials are passed through to the visible voxel behind.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock", (5, 3, 3): "clay"})
    hidden = np.zeros(len(chem.names), dtype=bool)
    hidden[_id(chem, "rock")] = True
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, hidden_mask=hidden)
    _assert_hit(hit, (5, 3, 3), (-1, 0, 0), (4, 3, 3), "voxel")

    # Shell visibility: hidden by default, pickable with show_shell.
    material, empty_mask = _ray_grid(chem, placements={(0, 3, 3): "rock", (4, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, show_shell=False)
    _assert_hit(hit, (4, 3, 3), (-1, 0, 0), (3, 3, 3), "voxel")
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, show_shell=True)
    _assert_hit(hit, (0, 3, 3), (-1, 0, 0), None, "voxel")
    material, empty_mask = _ray_grid(chem, placements={(0, 3, 3): "rock"})
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask) is None

    # Misses: empty grid, and a ray pointing away from the only voxel.
    material, empty_mask = _ray_grid(chem)
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask) is None
    material, empty_mask = _ray_grid(chem, placements={(4, 3, 3): "rock"})
    assert ray_pick_voxel((10.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask) is None

    # Origin inside a pickable cell: zero normal, no adjacent cell.
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock"})
    hit = ray_pick_voxel((3.5, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask)
    _assert_hit(hit, (3, 3, 3), (0, 0, 0), None, "voxel")


def test_ray_pick_plane_all_axes(chem: Chemistry) -> None:
    """Amendment 2: a ray through empty air lands on the plane cell, kind plane.

    For each axis the ray travels through air and reaches the
    plane layer (axis, index) before any voxel. The returned cell
    is the plane cell itself at that index, with the entered-face
    normal and adjacent = hit + normal. A reverse-direction ray
    along x pins the normal sign from the other side.
    """
    material, empty_mask = _ray_grid(chem)
    cases = [
        ((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), (0, 5), (5, 3, 3), (-1, 0, 0), (4, 3, 3)),
        ((3.5, -2.0, 3.5), (0.0, 1.0, 0.0), (1, 4), (3, 4, 3), (0, -1, 0), (3, 3, 3)),
        ((3.5, 3.5, -2.0), (0.0, 0.0, 1.0), (2, 6), (3, 3, 6), (0, 0, -1), (3, 3, 5)),
        ((10.0, 3.5, 3.5), (-1.0, 0.0, 0.0), (0, 2), (2, 3, 3), (1, 0, 0), (3, 3, 3)),
    ]
    for origin, direction, plane, coord, normal, adjacent in cases:
        hit = ray_pick_voxel(origin, direction, material, empty_mask, plane=plane)
        _assert_hit(hit, coord, normal, adjacent, "plane")


def test_ray_pick_voxel_in_front_of_plane_wins(chem: Chemistry) -> None:
    """Amendment 2: a pickable voxel nearer than the plane wins, kind voxel."""
    material, empty_mask = _ray_grid(chem, placements={(3, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=(0, 5))
    _assert_hit(hit, (3, 3, 3), (-1, 0, 0), (2, 3, 3), "voxel")


def test_ray_pick_plane_off_empty_air_is_none(chem: Chemistry) -> None:
    """Amendments 2 and 6: no plane, a missed plane layer, or a shell plane is None.

    With plane=None an empty-air ray misses. A plane on a layer
    the ray never enters also misses. A plane index on the shell
    is never returned while show_shell is False.
    """
    material, empty_mask = _ray_grid(chem)
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=None) is None
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=(1, 5)) is None
    assert ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, plane=(0, 0)) is None


def test_ray_pick_cut_face_target(chem: Chemistry) -> None:
    """Amendment 3: entering the cut boundary targets the first cell past it.

    With cut x at 4 the rock at x=6 is clipped away. The ray
    reaches no voxel inside the cut region, so it returns the
    first cell past the cut (5, 3, 3) with kind="cut". A rock
    inside the cut region in front of the boundary still wins
    as a normal voxel hit.
    """
    material, empty_mask = _ray_grid(chem, placements={(6, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, cut=(4, SIZE - 1, SIZE - 1))
    _assert_hit(hit, (5, 3, 3), (-1, 0, 0), (4, 3, 3), "cut")
    material, empty_mask = _ray_grid(chem, placements={(2, 3, 3): "rock", (6, 3, 3): "rock"})
    hit = ray_pick_voxel((-2.0, 3.5, 3.5), (1.0, 0.0, 0.0), material, empty_mask, cut=(4, SIZE - 1, SIZE - 1))
    _assert_hit(hit, (2, 3, 3), (-1, 0, 0), (1, 3, 3), "voxel")


def test_inspect_cell_fields_and_neighbor_reactions(chem: Chemistry) -> None:
    """All cell fields plus eligible versus ineligible neighbor reactions.

    Uses the shipped clay + fire contact reaction (clay becomes
    brick, temp_lo 500, from the compiled chem tables). At 800
    degrees on both cells the reaction is eligible now; with the
    clay cold at 20 degrees the same catalog entry is ineligible,
    mirroring the react pass rule that both cells must satisfy
    the temperature range. Out-of-bounds inspection raises.
    """
    clay, fire, brick = _id(chem, "clay"), _id(chem, "fire"), _id(chem, "brick")
    slot = int(np.argmax(np.array(chem.chance)[clay, fire] > 0))
    assert float(chem.chance[clay, fire, slot]) > 0
    cells = _modified(
        chem,
        materials={(3, 3, 3): "clay", (4, 3, 3): "fire", (3, 4, 3): "water"},
        temps={(3, 3, 3): 800.0, (4, 3, 3): 800.0, (3, 4, 3): 20.0},
        charges={(3, 3, 3): 12},
        burns={(3, 3, 3): 0, (4, 3, 3): 5},
        ages={(3, 3, 3): 6, (4, 3, 3): 2},
        lights={(3, 3, 3): 0.5},
    )
    odor = np.zeros(cells.odor.shape, dtype=np.float32)
    odor[1, 1, 1] = 0.75
    sound = np.zeros(cells.sound.shape, dtype=np.float32)
    sound[1, 1, 1] = 2.5
    cells = cells.replace(
        odor=jnp.asarray(odor, dtype=jnp.bfloat16),
        sound=jnp.asarray(sound, dtype=jnp.bfloat16),
    )
    info = inspect_cell(cells, chem, 3, 3, 3)
    expected_keys = {
        "x",
        "y",
        "z",
        "material",
        "material_name",
        "state",
        "temp",
        "charge",
        "burn",
        "age",
        "light",
        "odor",
        "sound",
        "reactions",
    }
    assert expected_keys <= set(info.keys())
    assert (info["x"], info["y"], info["z"]) == (3, 3, 3)
    assert int(info["material"]) == clay and info["material_name"] == "clay"
    assert int(info["state"]) == int(chem.state[clay])
    assert float(info["temp"]) == _bf16(800.0)
    assert int(info["charge"]) == 12 and int(info["burn"]) == 0 and int(info["age"]) == 6
    assert float(info["light"]) == _bf16(0.5)
    assert float(info["odor"]) == _bf16(0.75) and float(info["sound"]) == _bf16(2.5)
    for reaction in info["reactions"]:
        offset = (reaction["nx"] - 3, reaction["ny"] - 3, reaction["nz"] - 3)
        assert tuple(reaction["dir"]) == offset
        assert all(0 <= c < SIZE for c in (reaction["nx"], reaction["ny"], reaction["nz"]))
    hot = [r for r in info["reactions"] if (r["nx"], r["ny"], r["nz"]) == (4, 3, 3)]
    assert len(hot) == 1
    reaction = hot[0]
    assert int(reaction["neighbor_material"]) == fire and reaction["neighbor_name"] == "fire"
    assert int(reaction["prod_self"]) == int(chem.prod_a[clay, fire, slot])
    assert int(reaction["prod_self"]) == brick
    assert int(reaction["prod_neighbor"]) == int(chem.prod_b[clay, fire, slot])
    assert float(reaction["chance"]) == pytest.approx(float(chem.chance[clay, fire, slot]))
    assert float(reaction["temp_lo"]) == float(chem.temp_lo[clay, fire, slot])
    assert math.isinf(float(reaction["temp_hi"]))
    assert bool(reaction["eligible_now"]) is True

    cold = _modified(
        chem,
        materials={(3, 3, 3): "clay", (4, 3, 3): "fire"},
        temps={(3, 3, 3): 20.0, (4, 3, 3): 800.0},
    )
    cold_reactions = inspect_cell(cold, chem, 3, 3, 3)["reactions"]
    cold_hot = [r for r in cold_reactions if (r["nx"], r["ny"], r["nz"]) == (4, 3, 3)]
    assert len(cold_hot) == 1 and bool(cold_hot[0]["eligible_now"]) is False
    assert not any(bool(r["eligible_now"]) and int(r["prod_self"]) == brick for r in cold_reactions)

    # A shell corner has only in-bounds neighbors, and stays inspectable.
    corner = inspect_cell(cells, chem, 0, 0, 0)
    assert corner["material_name"] == "bedrock"
    assert all((r["nx"], r["ny"], r["nz"]) in {(1, 0, 0), (0, 1, 0), (0, 0, 1)} for r in corner["reactions"])
    for coord in ((-1, 3, 3), (SIZE, 3, 3), (3, -1, 3), (3, 3, SIZE)):
        with pytest.raises(ValueError):
            inspect_cell(cells, chem, *coord)


def _mixed_scene(chem: Chemistry) -> Scene:
    """Return a small mixed-field scene built on the empty_bodies helper."""
    cells = _modified(
        chem,
        size=6,
        materials={(2, 2, 2): "rock", (3, 3, 3): "water", (4, 4, 4): "fire", (5, 5, 5): "clay"},
        temps={(3, 3, 3): 90.0, (4, 4, 4): 800.0, (5, 5, 5): 33.5},
        charges={(2, 2, 2): -7, (5, 5, 5): 19},
        burns={(4, 4, 4): 5, (5, 5, 5): 3},
        ages={(2, 2, 2): 11, (5, 5, 5): 4},
        lights={(3, 3, 3): 1.5},
    )
    odor = np.zeros(cells.odor.shape, dtype=np.float32)
    odor[1, 2, 1] = 0.75
    sound = np.zeros(cells.sound.shape, dtype=np.float32)
    sound[2, 1, 2] = 2.25
    cells = cells.replace(
        odor=jnp.asarray(odor, dtype=jnp.bfloat16),
        sound=jnp.asarray(sound, dtype=jnp.bfloat16),
    )
    cfg = BodyConfig()
    bodies = empty_bodies(2, cfg)
    assert bodies.pos.shape == (2, 3) and bodies.alive.shape == (2,)
    assert not bool(np.any(np.array(bodies.alive)))
    bodies = bodies.replace(
        pos=jnp.asarray([[3, 4, 3], [5, 5, 5]], dtype=jnp.int32),
        facing=jnp.asarray([1, 2], dtype=jnp.int32),
        energy=jnp.asarray([88.5, 42.25], dtype=jnp.float32),
        health=jnp.asarray([77.5, 3.25], dtype=jnp.float32),
        body_temp=jnp.asarray([21.5, -3.25], dtype=jnp.float32),
        grounded=jnp.asarray([True, False]),
        inv_mat=jnp.asarray([[_id(chem, "water")], [_id(chem, "rock")]], dtype=jnp.uint8),
        inv_temp=jnp.asarray([[33.5], [-10.5]], dtype=jnp.bfloat16),
        inv_age=jnp.asarray([[4], [9]], dtype=jnp.uint8),
        inv_burn=jnp.asarray([[2], [1]], dtype=jnp.uint8),
        inv_has=jnp.asarray([[True], [False]]),
        alive=jnp.asarray([True, False]),
    )
    return Scene(
        cells=cells,
        bodies=bodies,
        seed=42,
        tick=7,
        step=3,
        pass_enabled=(True, True, False, True, True, True, False, True),
        pass_rates=(1, 8, 2, 2, 2, 2, 8, 2),
        agent_kinds=("random", "fixed"),
        physics_ticks=4,
        rng_key=jax.random.PRNGKey(12345),
        preset="contract_test",
    )


def _assert_scene_equal(left, right) -> None:
    """Assert two scenes match on every stored field, bit for bit."""
    _assert_cells_bit_equal(left.cells, right.cells)
    _assert_bodies_bit_equal(left.bodies, right.bodies)
    assert int(left.seed) == int(right.seed)
    assert int(left.tick) == int(right.tick)
    assert int(left.step) == int(right.step)
    assert int(left.physics_ticks) == int(right.physics_ticks)
    assert [bool(v) for v in left.pass_enabled] == [bool(v) for v in right.pass_enabled]
    assert [int(v) for v in left.pass_rates] == [int(v) for v in right.pass_rates]
    assert tuple(left.agent_kinds) == tuple(right.agent_kinds)
    assert left.preset == right.preset
    if left.rng_key is None or right.rng_key is None:
        assert left.rng_key is None and right.rng_key is None
    else:
        np.testing.assert_array_equal(np.array(left.rng_key), np.array(right.rng_key))


def _npz_dict(payload: bytes) -> dict:
    """Return a plain dict of arrays from npz bytes (no pickle)."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as zipped:
        return {name: np.array(zipped[name]) for name in zipped.files}


def _meta_of(arrays: dict) -> dict:
    """Return the decoded meta_json object from stored scene arrays."""
    return json.loads(bytes(np.asarray(arrays["meta_json"], dtype=np.uint8)).decode("utf-8"))


def test_scene_save_load_bit_identical_and_replay_identical(chem: Chemistry, canonical_pass_jits, tmp_path) -> None:
    """Save/load bit-identical; 2-tick replay deterministic; production 0-tick unchanged (mail 383 item 1).
    Every Cells/Bodies field (bfloat16 bits), seed, tick, step, physics_ticks, rng_key, pass arrays, agent_kinds, and
    preset survive. Replay steps both 2 ticks via `_step_scene_canonical`."""
    assert sandbox.SCENE_FORMAT_VERSION == 1
    scene = _mixed_scene(chem)
    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    payload = buf.getvalue()
    stored = _npz_dict(payload)
    expected_keys = {
        "format_version",
        "seed",
        "tick",
        "step",
        "physics_ticks",
        "rng_key",
        "pass_enabled",
        "pass_rates",
        "meta_json",
        *CELLS_FIELDS,
        *BODIES_FIELDS,
    }
    assert expected_keys <= set(stored.keys())
    assert int(np.asarray(stored["format_version"]).item()) == 1
    meta = _meta_of(stored)
    assert tuple(meta["material_names"]) == chem.names
    assert tuple(meta["agent_kinds"]) == scene.agent_kinds
    assert meta["preset"] == scene.preset
    loaded = load_scene(io.BytesIO(payload), chem)
    _assert_scene_equal(scene, loaded)
    save_scene(tmp_path / "scene.npz", scene, chem)
    _assert_scene_equal(scene, load_scene(tmp_path / "scene.npz", chem))

    bare = dataclasses.replace(scene, rng_key=None, preset=None)
    buf = io.BytesIO()
    save_scene(buf, bare, chem)
    loaded_bare = load_scene(io.BytesIO(buf.getvalue()), chem)
    assert loaded_bare.rng_key is None and loaded_bare.preset is None
    _assert_scene_equal(bare, loaded_bare)

    stepped = _step_scene_canonical(scene, canonical_pass_jits, 2)
    replayed = _step_scene_canonical(loaded, canonical_pass_jits, 2)
    _assert_scene_equal(stepped, replayed)
    prod = step_scene_ticks(scene, chem, 0)
    _assert_scene_equal(scene, prod)  # tick, step, bodies, and cells unchanged at 0 ticks (mail 383 item 1)
    before_temp = np.asarray(scene.cells.temp).view(np.uint16)
    after_temp = np.asarray(stepped.cells.temp).view(np.uint16)
    assert not np.array_equal(before_temp, after_temp)


@pytest.mark.slow
def test_step_scene_ticks_matches_canonical_two_ticks(chem: Chemistry, canonical_pass_jits) -> None:
    """Production 2-tick `step_scene_ticks` matches `_step_scene_canonical` bit for bit (slow; mail 383 item 1)."""
    scene = _mixed_scene(chem)
    _assert_scene_equal(step_scene_ticks(scene, chem, 2), _step_scene_canonical(scene, canonical_pass_jits, 2))


def test_scene_load_remaps_reordered_catalog_and_rejects_missing(chem: Chemistry) -> None:
    """Reordered stored material ids remap by name; a missing used name raises.

    The saved npz is tampered directly: the rock and water names
    swap places in meta_json and the stored rock/water ids swap
    in material and inv_mat. The named layout is unchanged, only
    its numbering changed, so loading against the original
    catalog must reproduce the original scene bit for bit.
    Renaming a used material to a name absent from the catalog
    must raise ValueError.
    """
    scene = _mixed_scene(chem)
    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    stored = _npz_dict(buf.getvalue())
    rock, water = _id(chem, "rock"), _id(chem, "water")

    def swapped_ids(values: np.ndarray) -> np.ndarray:
        """Return ids with rock and water swapped."""
        out = np.array(values)
        was_rock, was_water = out == rock, out == water
        out[was_rock], out[was_water] = water, rock
        return out

    meta = _meta_of(stored)
    names = list(meta["material_names"])
    i, j = names.index("rock"), names.index("water")
    names[i], names[j] = names[j], names[i]
    meta["material_names"] = names
    stored["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    stored["material"] = swapped_ids(stored["material"])
    stored["inv_mat"] = swapped_ids(stored["inv_mat"])
    tampered = io.BytesIO()
    np.savez(tampered, **stored)
    tampered.seek(0)
    loaded = load_scene(tampered, chem)
    _assert_cells_bit_equal(scene.cells, loaded.cells)
    _assert_bodies_bit_equal(scene.bodies, loaded.bodies)

    buf = io.BytesIO()
    save_scene(buf, scene, chem)
    stored = _npz_dict(buf.getvalue())
    meta = _meta_of(stored)
    names = list(meta["material_names"])
    names[names.index("rock")] = "rock_missing_xyz"
    meta["material_names"] = names
    stored["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    missing = io.BytesIO()
    np.savez(missing, **stored)
    missing.seek(0)
    with pytest.raises(ValueError):
        load_scene(missing, chem)


def test_agent_vision_mask_and_action_decode(chem: Chemistry) -> None:
    """Vision mask shape and occlusion, plus the 13-logit action decode.

    The mask returns slot, alive, pos, facing, aim_pos (one cell ahead along facing), visible_cells and
    touch_cells as (9, 9, 9) bool facing-frame patches matching senses, and the 16-value scalar exactly
    as sense_all computes it. A rock wall two cells ahead occludes the cell behind it. Decode order follows
    actions.py: turn, move_forward, move_side, jump_climb, aim_pitch, aim_yaw, signal, then interact over 7..12.
    """
    assert sandbox.PASS_NAMES == ("move", "support", "react", "heat", "fire", "charge", "life", "fields")
    assert [name + "_pass" for name in sandbox.PASS_NAMES] == [p.__name__ for p in DEFAULT_PASSES]
    assert sandbox.INTERACT_NAMES == ("none", "eat", "pick_up", "place", "dig", "push")

    size = 10  # mail 369: fewer cells; every asserted coordinate below is unchanged
    wall = {(8, y, z): "rock" for y in range(4, 9) for z in range(4, 9)}
    cells = _modified(chem, size=size, materials=wall)
    cfg = BodyConfig()
    bodies = empty_bodies(2, cfg).replace(
        pos=jnp.asarray([[6, 6, 6], [2, 2, 2]], dtype=jnp.int32),
        facing=jnp.asarray([0, 3], dtype=jnp.int32),
        energy=jnp.full((2,), 100.0, dtype=jnp.float32),
        health=jnp.full((2,), 100.0, dtype=jnp.float32),
        body_temp=jnp.full((2,), 20.0, dtype=jnp.float32),
        alive=jnp.asarray([True, False]),
    )
    mask = agent_vision_mask(cells, bodies, chem, cfg, 0)
    for key in ("slot", "alive", "pos", "facing", "aim_pos", "visible_cells", "touch_cells", "scalar"):
        assert key in mask
    assert int(mask["slot"]) == 0 and bool(mask["alive"]) is True
    assert tuple(int(v) for v in mask["pos"]) == (6, 6, 6)
    assert int(mask["facing"]) == 0
    assert tuple(int(v) for v in mask["aim_pos"]) == (7, 6, 6)
    visible = np.asarray(mask["visible_cells"])
    touch = np.asarray(mask["touch_cells"])
    assert visible.shape == (9, 9, 9) and visible.dtype == bool
    assert touch.shape == (9, 9, 9) and touch.dtype == bool
    assert bool(np.all(~visible | touch))
    assert bool(visible[2, 4, 4]) and bool(visible[3, 4, 4]) and bool(visible[4, 4, 4])
    assert not bool(visible[5, 4, 4])
    assert not bool(np.any(visible[0])) and not bool(np.any(visible[1]))
    _, scalar_all, _ = sense_all(cells, bodies, chem, cfg)
    scalar = np.asarray(mask["scalar"])
    assert scalar.shape == (16,)
    np.testing.assert_array_equal(scalar, np.array(scalar_all[0]))

    dead = agent_vision_mask(cells, bodies, chem, cfg, 1)
    assert int(dead["slot"]) == 1 and bool(dead["alive"]) is False
    assert tuple(int(v) for v in dead["pos"]) == (2, 2, 2) and int(dead["facing"]) == 3
    assert np.asarray(dead["scalar"]).shape == (16,)
    assert bool(np.all(np.asarray(dead["scalar"]) == 0))

    logits = np.asarray([0.5, -0.25, 0.75, 1.0, -0.5, 0.25, 0.9, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0], dtype=np.float32)
    decoded = decode_action_logits(logits)
    assert float(decoded["turn"]) == pytest.approx(0.5)
    assert float(decoded["move_forward"]) == pytest.approx(-0.25)
    assert float(decoded["move_side"]) == pytest.approx(0.75)
    assert float(decoded["jump_climb"]) == pytest.approx(1.0)
    assert float(decoded["aim_pitch"]) == pytest.approx(-0.5)
    assert float(decoded["aim_yaw"]) == pytest.approx(0.25)
    assert float(decoded["signal"]) == pytest.approx(0.9)
    assert decoded["interact"] == "pick_up"
    np.testing.assert_array_equal(np.asarray(decoded["logits"]), logits)
    tied = decode_action_logits(jnp.asarray(np.zeros(13, dtype=np.float32)))
    assert tied["interact"] == "none"
    assert float(tied["turn"]) == pytest.approx(0.0)


def test_sandbox_names_no_material(chem: Chemistry) -> None:
    """sandbox.py contains zero quoted catalog material names."""
    text = Path(sandbox.__file__).read_text()
    for name in chem.names:
        assert f'"{name}"' not in text
        assert f"'{name}'" not in text


def test_box_from_plane_corners_and_height_volume(chem: Chemistry) -> None:
    """Amendment 6: a box from two plane corners plus height fills its volume.

    Two downward rays land on the y=2 work plane at (3, 2, 3) and
    (5, 2, 4) with normal (0, 1, 0). Extending the second corner
    by height 3 along the normal gives the far corner (5, 4, 4).
    The box edit between those corners changes exactly the
    inclusive volume x 3..5, y 2..4, z 3..4, and swapping the
    corners gives the identical result.
    """
    material, empty_mask = _ray_grid(chem)
    hit_a = ray_pick_voxel((3.5, 10.0, 3.5), (0.0, -1.0, 0.0), material, empty_mask, plane=(1, 2))
    hit_b = ray_pick_voxel((5.5, 10.0, 4.5), (0.0, -1.0, 0.0), material, empty_mask, plane=(1, 2))
    _assert_hit(hit_a, (3, 2, 3), (0, 1, 0), (3, 3, 3), "plane")
    _assert_hit(hit_b, (5, 2, 4), (0, 1, 0), (5, 3, 4), "plane")
    normal = tuple(hit_a["normal"])
    height = 3
    corner_a = (hit_a["x"], hit_a["y"], hit_a["z"])
    corner_b = (hit_b["x"], hit_b["y"], hit_b["z"])
    far_b = tuple(corner_b[a] + normal[a] * (height - 1) for a in range(3))
    assert far_b == (5, 4, 4)
    rock = _id(chem, "rock")
    empty_id = _empty_id(chem)

    def box_edit(first: tuple, second: tuple) -> dict:
        """Return a box edit dict between two corner cells."""
        return {
            "op": "box",
            "x0": first[0],
            "y0": first[1],
            "z0": first[2],
            "x1": second[0],
            "y1": second[1],
            "z1": second[2],
            "material": rock,
        }

    cells = initial_cells(Config(SIZE, SIZE, SIZE), chem)
    snap = _snap(cells)
    out = apply_edit(cells, box_edit(corner_a, far_b), chem)
    _assert_cells_unchanged(cells, snap)
    expected = np.array(snap["material"])
    expected[3:6, 2:5, 3:5] = rock
    np.testing.assert_array_equal(np.array(out.material), expected)
    for outside in ((2, 2, 3), (6, 2, 3), (3, 1, 3), (3, 5, 3), (3, 2, 2), (3, 2, 5)):
        assert int(out.material[outside]) == empty_id
    swapped = apply_edit(initial_cells(Config(SIZE, SIZE, SIZE), chem), box_edit(far_b, corner_a), chem)
    _assert_cells_bit_equal(out, swapped)
