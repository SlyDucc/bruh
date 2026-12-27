"""Check Stage 4 world alignment and held-out conditions on scripted inputs."""

from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import building

SCHEDULE = [(10, 0, torch.tensor(1)), (20, 1, torch.tensor(2))]


@pytest.fixture(params=[building.DAM, building.STEP_UP], ids=["dam", "step_up"])
def evaluator(request, monkeypatch):
    task = request.param
    args = Namespace(
        grid=[14, 10, 14],
        steps=5,
        inventory_size=4,
        physics_ticks=1,
        fluid_flow=True,
        bricks=4,
        breach_width=1,
        ledge_height=3,
    )
    launches = []
    builders = []

    def cells(grid, chem, seed, side, **kwargs):
        assert kwargs == {task.dimension: getattr(args, task.dimension), "n_bricks": 4}
        return torch.tensor(seed), np.zeros((1, 3)), {task.masks[0]: seed, task.masks[1]: side, "top_y": 6}

    def states(cfg, chem, brain, cells, spawn, keys, groups):
        assert cfg.fluid_flow and cfg.body.inventory_size == 4
        assert chem == "base"
        np.testing.assert_array_equal(keys, [1, 2])
        return cells.repeat_interleave(groups)

    def make_rollout(chem, brain, cfg, steps, meta):
        assert chem == "rollout"
        builders.append(cfg.body.allow_place)

        def run(state, genomes, first, second):
            launches.append(len(state))
            np.testing.assert_array_equal(first, state)
            np.testing.assert_array_equal(second, state // 10 - 1)
            placed = torch.full((len(state),), cfg.body.allow_place)
            return genomes + state[:, None], genomes, first, second, placed, placed

        return run

    monkeypatch.setattr(building, "build_batched_states", states)
    variant = replace(task, build_cells=cells, make_rollout=make_rollout, rollout_chem=lambda chem: "rollout")
    return building.BuildingEvaluator(variant, "base", args), launches, builders


def test_chunk_crosses_seed_boundary(evaluator, monkeypatch):
    runner, launches, _ = evaluator
    monkeypatch.setattr(building, "MAX_WORLDS", 3)
    food, alive, flags = runner.episode_grouped(object(), torch.tensor([[1.0], [2.0]]), SCHEDULE)
    assert launches == [3, 1]
    np.testing.assert_array_equal(food[..., 0], [[11, 12], [21, 22]])
    np.testing.assert_array_equal(alive[..., 0], [[1, 2], [1, 2]])
    np.testing.assert_array_equal(flags[..., 0], [[10, 10], [20, 20]])


def test_paired_evaluation_uses_same_seeds_and_separate_placement_policy(evaluator):
    runner, launches, builders = evaluator
    brain = object()
    original = torch.tensor([[1.0], [3.0]])
    knockout = torch.zeros_like(original)
    denied = runner.episode_worlds(brain, original, SCHEDULE, allow_place=False)
    active, off = runner.episode_worlds_pair(brain, original, knockout, SCHEDULE)
    assert active == runner.episode_worlds(brain, original, SCHEDULE)
    assert launches == [2, 4, 2]
    assert builders == [False, True]
    assert active["food"] == denied["food"] == 17
    assert off["food"] == 15
    assert active["building_verified"] == off["building_verified"] == 1
    assert denied["building_verified"] == 0
    assert active[runner.task.flags[0][1]] == 15
    assert active[runner.task.flags[1][1]] == 0.5


@pytest.mark.parametrize("task, name", [(building.DAM, "dam_builder"), (building.STEP_UP, "step_builder")])
def test_scripted_baseline_names_and_placement(task, name):
    class Recorder:
        def episode_worlds(self, brain, genomes, schedules, allow_place=True):
            if isinstance(brain, building.RandomAgent):
                assert genomes.shape == (2, 1)
                return {"food": 2, "building_verified": 0}
            assert isinstance(brain, task.builder)
            assert genomes["target_rgb"].shape[:2] == (2, 1)
            return {"food": 5 if allow_place else 1, "building_verified": float(allow_place)}

    runner = Recorder()
    runner.task = task
    result = building._baselines(Namespace(smoke=False, eval_seeds=2), runner, 1, SCHEDULE)
    assert result == {
        "random_food": 2,
        "random_verified_frac": 0,
        f"{name}_food": 5,
        f"{name}_verified_frac": 1,
        f"{name}_no_place_food": 1,
        f"{name}_no_place_verified_frac": 0,
    }
