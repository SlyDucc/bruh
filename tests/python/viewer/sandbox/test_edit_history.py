"""Undo and redo change only the edited cells, and one pointer stroke is one step."""

import io
import json

import numpy as np
import pytest

from evolutionary_neural_networks.matter.sandbox import apply_edit, load_scene
from evolutionary_neural_networks.viewer.sandbox.edit_history import EditHistory
from evolutionary_neural_networks.viewer.sandbox.settings import SandboxSimConfig
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimulation
from evolutionary_neural_networks.viewer.server import MAX_BODY


@pytest.fixture(params=[False, True], ids=["block", "face"])
def sim(request):
    config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, preset="empty", warmup=False, fluid_flow=request.param)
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
    owner._cells = owner._cells.replace(temp=owner._cells.temp.at[5, 5, 5].set(99))  # One simulated change.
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
