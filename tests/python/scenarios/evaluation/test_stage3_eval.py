"""Check Stage 3 world alignment, rotated masks, baselines, and scoring without compiling physics."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.evaluation import stage3
from evolutionary_neural_networks.scenarios.runner.stage_runner import StageResult

SCHEDULES = [(10, 0, 1), (20, 1, 2)]


@pytest.fixture
def evaluator(monkeypatch):
    cfg = WorldConfig(grid=Config(12, 8, 12), max_agents=1, physics_ticks=1)
    launches = []
    compiled = []

    def cells(grid, chem, seed, side):
        assert chem == "chem"
        return seed, np.zeros((1, 3), dtype=np.int32), {"berm_mask": seed, "terrace_mask": side}

    def states(world_cfg, chem, brain, cells_batch, spawn_batch, keys, groups):
        assert world_cfg == cfg and chem == "chem"
        np.testing.assert_array_equal(keys, [1, 2])
        assert spawn_batch.shape == (2, 1, 3)
        return np.repeat(cells_batch, groups)

    def make_rollout(chem, brain, world_cfg, steps):
        no_dig = replace(cfg, body=replace(cfg.body, dig_strength=-1.0))
        assert chem == "chem" and world_cfg in (cfg, no_dig) and steps == 10
        compiled.append(id(brain))

        def run(state, genomes, berm, terrace):
            launches.append(len(state))
            np.testing.assert_array_equal(berm, state)
            np.testing.assert_array_equal(terrace, state // 10 - 1)
            food = genomes + state[:, None] * (world_cfg == cfg)
            alive = np.full_like(genomes, 10.0)
            ones = np.ones(len(state), dtype=np.float32)
            zeros = np.zeros(len(state), dtype=np.float32)
            return food, alive, berm, terrace, ones, zeros, zeros, ones

        return run

    monkeypatch.setattr(stage3, "jnp", np)
    monkeypatch.setattr(stage3, "build_stage3_cells", cells)
    monkeypatch.setattr(stage3, "build_batched_states", states)
    monkeypatch.setattr(stage3, "make_stage3_rollout", make_rollout)
    return stage3.Stage3Evaluator("chem", cfg, steps=10), launches, compiled


def test_chunk_crosses_seed_boundary_and_aligns_masks(evaluator, monkeypatch):
    runner, launches, compiled = evaluator
    monkeypatch.setattr(stage3, "MAX_WORLDS", 3)
    brain = object()
    food, alive, flags = runner.episode_grouped(brain, np.array([[1], [2]], dtype=np.float32), SCHEDULES)
    assert launches == [3, 1]
    assert len(compiled) == 1
    np.testing.assert_array_equal(food[..., 0], [[11, 12], [21, 22]])
    np.testing.assert_array_equal(alive[..., 0], [[10, 10], [10, 10]])
    np.testing.assert_array_equal(flags[..., 0], [[10, 10], [20, 20]])
    np.testing.assert_array_equal(flags[..., 1], [[0, 0], [1, 1]])
    np.testing.assert_array_equal(flags[..., 5], [[1, 1], [1, 1]])


def test_paired_evaluation_matches_single_and_reuses_rollout(evaluator):
    runner, launches, compiled = evaluator
    brain = object()
    plastic = np.array([[1], [3]], dtype=np.float32)
    knockout = np.zeros_like(plastic)
    ev, ko = runner.episode_worlds_pair(brain, plastic, knockout, SCHEDULES)
    assert ev == runner.episode_worlds(brain, plastic, SCHEDULES)
    assert ko == runner.episode_worlds(brain, knockout, SCHEDULES)
    assert launches == [4, 2, 2]
    assert len(compiled) == 1
    assert ev["food"] == 17.0 and ko["food"] == 15.0
    assert ev["berm_dug"] == 15.0 and ev["water_in_terrace"] == 0.5 and ev["chain_verified"] == 1.0


def test_no_dig_arm_has_its_own_rollout(evaluator):
    runner, launches, compiled = evaluator
    brain, genomes = object(), np.array([[1], [3]], dtype=np.float32)
    assert runner.episode_worlds(brain, genomes, SCHEDULES)["food"] == 17.0
    assert runner.episode_worlds(brain, genomes, SCHEDULES, allow_dig=False)["food"] == 2.0
    assert launches == [2, 2] and len(compiled) == 2


def test_no_block_is_soft_enough_for_the_no_dig_body():
    evaluator = stage3.Stage3Evaluator(None, WorldConfig(grid=Config(12, 8, 12), max_agents=1), steps=1)
    assert np.min(compile_catalog().hardness) > evaluator._no_dig_cfg.body.dig_strength


def test_baselines_smoke_and_real_paths():
    smoke = stage3._baselines(Namespace(smoke=True, eval_seeds=2), None, 1, SCHEDULES)
    assert smoke == {
        "random_food": 0.0,
        "random_chain_frac": 0.0,
        "reactive_food": 0.0,
        "reactive_chain_frac": 0.0,
        "wait_food": 0.0,
        "wait_chain_frac": 0.0,
        "chain_agent_food": 0.0,
        "chain_agent_chain_frac": 0.0,
    }

    class Recorder:
        def episode_worlds(self, brain, genomes, schedules):
            assert schedules == SCHEDULES
            if isinstance(brain, stage3.RandomAgent):
                assert genomes.shape == (2, 1)
                return {"food": 1.0, "chain_verified": 0.0}
            if isinstance(brain, stage3.ReactiveForager):
                return {"food": 2.0, "chain_verified": 0.1}
            if isinstance(brain, stage3.WaitNearWater):
                return {"food": 3.0, "chain_verified": 0.2}
            assert isinstance(brain, stage3.ChainAgent)
            return {"food": 8.0, "chain_verified": 1.0}

    real = stage3._baselines(Namespace(smoke=False, eval_seeds=2), Recorder(), 1, SCHEDULES)
    assert real["random_food"] == 1.0 and real["reactive_food"] == 2.0
    assert real["wait_food"] == 3.0 and real["chain_agent_chain_frac"] == 1.0


def test_build_summary_judges_best_checkpoint():
    args = Namespace(seed=1, pop=4, gens=2, steps=20, survival_weight=0.005, init_genome=None)
    baselines = {
        "random_food": 1.0,
        "random_chain_frac": 0.0,
        "reactive_food": 4.0,
        "reactive_chain_frac": 0.0,
        "wait_food": 4.0,
        "wait_chain_frac": 0.0,
        "chain_agent_food": 6.0,
        "chain_agent_chain_frac": 1.0,
    }
    ctx = SimpleNamespace(args=args, agents=1, baselines=baselines)
    best_ev = {
        "food": 6.0,
        "alive_steps": 20.0,
        "berm_dug": 1.0,
        "water_in_terrace": 1.0,
        "irrigated_growth": 1.0,
        "seed_placed": 0.0,
        "plant_sprouted": 0.0,
        "chain_verified": 0.8,
    }
    ko = {**best_ev, "food": 2.0, "chain_verified": 0.0}
    final_ev = {**best_ev, "food": 1.0, "chain_verified": 0.0}
    best, last = (best_ev, ko, 5.0), (final_ev, ko, None)
    result = StageResult(best_payload=best, last_payload=last, best_gen=0, last_best_single=None)
    summary, line = stage3.build_summary(ctx, result, started=0.0)
    assert summary["stage3_pass"] is True
    assert summary["best_gen"] == 0 and (summary["best_eval_food_no_dig"], summary["final_eval_food_no_dig"]) == (
        5.0,
        None,
    )
    assert summary["ratio_vs_reactive"] == pytest.approx(1.5)
    assert summary["ratio_vs_wait"] == pytest.approx(1.5)
    assert "stage3_pass=True" in line and "best_food=6.000" in line
