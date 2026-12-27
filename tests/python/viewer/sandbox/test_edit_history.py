"""Undo and redo change only the edited cells, and one pointer stroke is one step."""

import io
import json

import numpy as np
import pytest

from evolutionary_neural_networks.sim_adapter.step import run_tick
from evolutionary_neural_networks.tensors import updated
from evolutionary_neural_networks.viewer.sandbox.edit_history import EditHistory
from evolutionary_neural_networks.viewer.sandbox.scene_io import apply_edit, load_scene
from evolutionary_neural_networks.viewer.sandbox.settings import SandboxSimConfig
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimulation
from evolutionary_neural_networks.viewer.server import MAX_BODY


@pytest.fixture(params=[False, True], ids=["block", "face"])
def sim(request):
    config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, preset="empty", fluid_flow=request.param)
    return SandboxSimulation(config)


def _paint(x, material=1, **extra):
    return {"op": "paint", "x": x, "y": 3, "z": 3, "material": material, **extra}


def _edit(sim, x, **extra):
    return sim.control({"action": "edit", "edit": _paint(x, **extra)})


def _material(sim, x):
    return int(sim._state._cells.material[x, 3, 3])


def test_undo_keeps_the_simulation_after_the_edit(sim):
    air = _material(sim, 2)
    _edit(sim, 2)
    owner = sim._state
    owner._cells = owner._cells.replace(temp=updated(owner._cells.temp, (5, 5, 5), 99))  # One simulated change.
    sim.control({"action": "undo"})
    assert _material(sim, 2) == air and float(owner._cells.temp[5, 5, 5]) == 99
    sim.control({"action": "redo"})
    assert _material(sim, 2) == 1 and float(owner._cells.temp[5, 5, 5]) == 99


def test_undo_without_simulation_is_exact(sim):
    before = sim._state._cells
    _edit(sim, 2)
    after = sim._state._cells
    sim.control({"action": "undo"})
    assert sim._state._cells is before
    sim.control({"action": "redo"})
    assert sim._state._cells is after


@pytest.mark.parametrize("ticks", [False, True])
def test_one_stroke_is_one_step(sim, ticks):
    air = _material(sim, 2)
    owner = sim._state
    for x in (2, 3, 2):
        _edit(sim, x, stroke="a", material=1 if x == 3 or air == _material(sim, 2) else 2)
        if ticks:
            owner._cells = owner._cells.replace(age=owner._cells.age + 0)
    assert _edit(sim, 4, stroke="b")["undo_depth"] == 2
    assert sim.control({"action": "undo"})["undo_depth"] == 1
    assert (_material(sim, 2), _material(sim, 3), _material(sim, 4)) == (2, 1, air)
    sim.control({"action": "undo"})
    assert (_material(sim, 2), _material(sim, 3)) == (air, air)
    sim.control({"action": "redo"})
    assert (_material(sim, 2), _material(sim, 3)) == (2, 1)


def test_history_limits_and_errors(sim):
    chem, cells = sim._state._chem, sim._state._cells
    history = EditHistory(limit=2)
    with pytest.raises(ValueError, match="undo"):
        history.undo(cells, chem)
    for x in (2, 3, 4):
        after = apply_edit(cells, _paint(x), chem)
        history.record(cells, after)
        cells = after
    assert history.undo_depth == 2
    history.undo(cells, chem)
    history.record(cells, cells)
    with pytest.raises(ValueError, match="redo"):
        history.redo(cells, chem)
    for stroke in (5, "", "x" * 65):
        with pytest.raises(ValueError, match="stroke"):
            _edit(sim, 2, stroke=stroke)


def test_genome_agents_need_a_genome(sim):
    assert "genome" not in sim.info()["agent_kinds"]


@pytest.mark.parametrize(("kind", "message"), [("genome", "start the sandbox with a genome"), ("alien", "alien")])
def test_a_scene_with_an_agent_that_cannot_run_is_refused(sim, kind, message):
    sim.control({"action": "spawn_agent", "kind": "random", "x": 3, "y": 3, "z": 3})
    owner = sim._state
    owner._kinds[0] = kind
    raw = sim.export_scene_bytes()
    owner._kinds[0] = "random"
    cells = owner._cells
    with pytest.raises(ValueError, match=message):
        sim.import_scene_bytes(raw)
    assert owner._cells is cells
    owner._kinds[0] = kind
    # A dead agent keeps its kind, but it does not run again.
    owner._bodies = owner._bodies.replace(alive=updated(owner._bodies.alive, 0, False))
    sim.import_scene_bytes(sim.export_scene_bytes())
    assert not owner._bodies.alive.any()


def test_the_server_takes_the_largest_batch_of_the_page():
    edit = {"op": "paint", "x": 100, "y": 100, "z": 100, "material": 10, "brush_size": 0, "brush_shape": "sphere"}
    batch = {"op": "batch", "epoch": 1000, "stroke": "x" * 64, "edits": [{**edit, "include_shell": False}] * 512}
    assert len(json.dumps({"action": "edit", "edit": batch})) < MAX_BODY


def _npy():
    out = io.BytesIO()
    np.save(out, np.zeros(3))
    return out.getvalue()


@pytest.mark.parametrize("raw", [b"", b"text", b"PK\x03\x04broken", _npy()])
def test_a_file_that_is_no_scene_gives_a_plain_error(sim, raw):
    with pytest.raises(ValueError, match="not a readable scene"):
        load_scene(io.BytesIO(raw), sim._state._chem)


def test_undo_brings_back_the_moisture_that_a_tick_removed(sim):
    owner = sim._state
    soil = owner._chem.names.index("soil")
    _edit(sim, 2, material=soil)
    owner._cells = owner._cells.replace(moisture=updated(owner._cells.moisture, (2, 3, 3), 90))
    sim.control({"action": "edit", "edit": {"op": "erase", "x": 2, "y": 3, "z": 3}})
    cells = owner._cells
    owner._cells = run_tick(cells, owner._chem, owner.rng_key, owner.tick, passes=("moisture",))
    assert int(owner._cells.moisture[2, 3, 3]) == 0
    sim.control({"action": "undo"})
    assert _material(sim, 2) == soil and int(owner._cells.moisture[2, 3, 3]) == 90


def test_undo_keeps_the_moisture_of_a_cell_with_the_same_material(sim):
    owner = sim._state
    soil = owner._chem.names.index("soil")
    _edit(sim, 2, material=soil)
    owner._cells = owner._cells.replace(temp=updated(owner._cells.temp, (2, 3, 3), 80))
    _edit(sim, 2, material=soil)  # This edit changes only the temperature of the cell.
    owner._cells = owner._cells.replace(moisture=updated(owner._cells.moisture, (2, 3, 3), 70))
    sim.control({"action": "undo"})
    assert float(owner._cells.temp[2, 3, 3]) == 80 and int(owner._cells.moisture[2, 3, 3]) == 70


def test_undo_after_simulation_brings_back_digging_and_stops_the_flow(sim):
    owner = sim._state
    cells = owner._cells.replace(dig_progress=updated(owner._cells.dig_progress, (2, 3, 3), 2))
    owner._cells = cells
    _edit(sim, 2)
    if owner._fluid_flow:
        cells = owner._cells
        owner._cells = cells.replace(velocity_m_s=cells.velocity_m_s + 1)
    else:
        owner._cells = owner._cells.replace(age=owner._cells.age + 0)
    sim.control({"action": "undo"})
    assert int(owner._cells.dig_progress[2, 3, 3]) == 2
    if owner._fluid_flow:
        assert not owner._cells.velocity_m_s[:, 2, 3, 3].any() and (owner._cells.velocity_m_s[:, 5, 5, 5] == 1).all()


def test_restore_clears_the_edits_of_the_world_before_it(sim):
    sim.control({"action": "snapshot"})
    _edit(sim, 2)
    _edit(sim, 3)
    sim.control({"action": "undo"})
    status = sim.control({"action": "restore"})
    assert (status["undo_depth"], status["redo_depth"]) == (0, 0)


def _damage(sim, **changes):
    """Return the scene of `sim` as a file with some of its arrays replaced."""
    with np.load(io.BytesIO(sim.export_scene_bytes())) as saved:
        arrays = {**saved, **changes}
    out = io.BytesIO()
    np.savez(out, **arrays)
    return out.getvalue()


def test_a_damaged_scene_is_refused_and_keeps_the_world(sim):
    raw = sim.export_scene_bytes()
    packed = io.BytesIO()
    np.savez_compressed(packed, material=np.arange(4096))
    corrupt = bytearray(packed.getvalue())
    corrupt[60:100] = b"\xff" * 40
    cells = sim._state._cells
    no_names = np.frombuffer(b"{}", dtype=np.uint8)
    names = json.dumps({"material_names": list(sim._state._chem.names), "agent_kinds": None}).encode()
    no_kinds = np.frombuffer(names, dtype=np.uint8)
    small = np.zeros((2, 2, 2), dtype=np.uint16)
    for damaged, message in (
        (bytes(corrupt), "not a readable scene"),
        (_damage(sim, meta_json=no_names), "material names"),
        (_damage(sim, meta_json=no_kinds), "agent kinds"),
        (_damage(sim, temp=small), "field temp"),
        (_damage(sim, pos=small), "field pos"),
    ):
        with pytest.raises(ValueError, match=message):
            sim.import_scene_bytes(damaged)
    assert sim._state._cells is cells
    sim.import_scene_bytes(raw)
