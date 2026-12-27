"""Check ADR 0020 motion across sandbox edits, snapshots, undo and scene imports."""

import pytest
import torch

from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

pytestmark = pytest.mark.xdist_group("world")


def _same(sim, expected):
    actual = sim._state._cells
    assert type(actual) is type(expected)
    for left, right in zip(tree_leaves(actual), tree_leaves(expected), strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_flow_undo_snapshot_and_import(chem):
    config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, physics_ticks=1, fluid_flow=True, preset=None)
    sim = SandboxSimulation(config, chem=chem)

    def paint(name):
        edit = dict(op="paint", material=chem.names.index(name), x=2, y=3, z=2)
        sim.control(dict(action="edit", edit=edit))

    sim.control(dict(action="passes", enabled=[True] + [False] * 8))
    paint("water")
    sim.step_once()
    moving = sim._state._cells
    assert moving.exchange_displacement[2, 2, 2] < 0
    sim.control(dict(action="snapshot"))
    saved = sim.export_scene_bytes()
    paint("rock")
    assert sim._state._cells.exchange_displacement[2, 2, 2] == 0
    sim.control(dict(action="undo"))
    _same(sim, moving)
    sim.control(dict(action="redo"))
    sim.control(dict(action="restore"))
    _same(sim, moving)
    sim.step_once()
    continued = sim._state._cells
    fresh = SandboxSimulation(SandboxSimConfig(size_x=8, size_y=8, size_z=8), chem=chem)
    fresh.import_scene_bytes(saved)
    fresh.start()
    fresh.stop()
    _same(fresh, moving)
    fresh.step_once()
    _same(fresh, continued)


@pytest.mark.parametrize("flags", [[], ["--fluid-flow"], ["--no-fluid-flow"]])
def test_solver_precedence_across_import_reset_and_preset(chem, flags):
    from evolutionary_neural_networks.sim_adapter.cells import FluidCells
    from evolutionary_neural_networks.viewer.matter import parse_args

    def sandbox(choice):
        config = SandboxSimConfig(size_x=8, size_y=8, size_z=8, fluid_flow=choice, preset=None)
        return SandboxSimulation(config, chem=chem)

    args = parse_args(flags)
    sim = sandbox(args.fluid_flow)
    for saved in (True, False):
        sim.import_scene_bytes(sandbox(saved).export_scene_bytes())
        expected = saved if not flags else flags == ["--fluid-flow"]
        assert isinstance(sim._state._cells, FluidCells) == expected
        sim.reset_state()
        assert isinstance(sim._state._cells, FluidCells) == expected
        sim.control(dict(action="preset", name="empty"))
        assert isinstance(sim._state._cells, FluidCells) == expected
        sim.reset_state()
        assert isinstance(sim._state._cells, FluidCells) == expected
