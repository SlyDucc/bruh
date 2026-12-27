"""Check Stage 1 scheduling, allocation accounting and reusable batches (issue 278)."""

import runpy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from check_stage1 import GridOutputs, check, cost, scheduled_ticks, stage1_args

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation

HERE = Path(__file__).resolve().parent
pytestmark = pytest.mark.xdist_group("world")


def test_gate_matches_stage1():
    experiments = HERE.parents[2] / "experiments"
    stage = stage1_args([])
    assert stage.physics_ticks == 1
    assert stage1_args(["--physics-ticks", "4"]).physics_ticks == 4
    gate = runpy.run_path(str(experiments / "gates/gate5_speed.py"))["parse_args"]([])
    for name in ("pop", "agents_per_world", "elites", "seeds", "steps", "physics_ticks", "grid"):
        assert getattr(stage, name) == getattr(gate, name), name


def test_scheduled_ticks_count_conditions_and_final_holdout():
    args = stage1_args(["--selection", "memory", "--gens", "4", "--eval-every", "2"])
    unit = args.pop // args.agents_per_world * args.steps * args.physics_ticks
    train = unit * args.seeds
    validation = unit * args.eval_seeds
    holdout = unit * args.holdout_seeds
    # Validation runs at generations 0, 2 and 3.
    assert scheduled_ticks(args) == (train, validation, holdout, 4 * train + 3 * validation + holdout)
    args.holdout_every_eval = True
    assert scheduled_ticks(args)[-1] == 4 * train + 3 * (validation + holdout)
    args.run_knockout = True
    assert scheduled_ticks(args)[-1] == 4 * train + 6 * (validation + holdout)


def test_profile_counts_intermediate_allocations_and_matrix_flops():
    value = torch.ones((4, 4))
    totals = cost(lambda: torch.mm(value.clone(), value))
    assert totals["bytes"] >= 2 * value.nbytes
    assert totals["flops"] == 2 * 4**3


def test_grid_allocations_exclude_views_and_workspace(chem):
    cells = initial_cells(Config(4, 4, 4), chem)
    with GridOutputs(cells) as grids:
        cells.material.contiguous()
        cells.material.clone().view_as(cells.material)
        cells.temp.clone()
        torch.empty((cells.material.numel(),), dtype=torch.uint8)
    assert grids.byte_count == cells.material.nbytes + cells.temp.nbytes


def test_check_rejects_missing_work_and_cost_overruns():
    assert check("work", holdout_world_ticks=0)
    assert not check("work", holdout_world_ticks=1)
    assert not check("step", flops=-1)
    assert not check("step", flops=float("nan"))


@pytest.mark.parametrize(
    "settings",
    [{}, {"architecture": "gru"}, {"synapse_levels": 7, "synapse_slots": 32}],
    ids=["growing", "gru", "list"],
)
def test_fresh_brains_with_equal_config_replay_the_population(settings):
    config = replace(matter_brain_config(hidden_max=2), **settings)
    first, other, replay = [tree_leaves(random_population(make_brain(config), 2, seed)) for seed in (7, 8, 7)]
    assert all(torch.equal(a, b) for a, b in zip(first, replay, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(first, other, strict=True))


def test_viewer_reuses_population_between_steps():
    sim = MatterSimulation(MatterSimConfig(size_x=8, size_y=8, size_z=8, num_agents=2, physics_ticks=1))
    sim.step_once()
    genomes = sim._genomes
    step = sim._step_fn
    sim.step_once()
    sim.step_once()
    assert sim._genomes is genomes
    assert sim._step_fn is step
    assert sim.status()["step"] == 3
