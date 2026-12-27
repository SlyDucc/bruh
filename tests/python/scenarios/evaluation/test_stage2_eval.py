"""Check Stage 2 world alignment, shift schedules, baselines, and scoring with a scripted rollout."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import stage2
from evolutionary_neural_networks.scenarios.runner.stage_runner import StageResult
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config

SCHEDULES = [(10, torch.tensor(1), 0, 5), (20, torch.tensor(2), 1, 7)]


@pytest.fixture
def evaluator(monkeypatch):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1)
    launches = []
    rollouts = []

    def cells(grid, chem, seed, agents):
        assert chem == "chem_a" and agents == 2
        return torch.tensor(seed), np.full((agents, 3), seed, dtype=np.int32)

    def states(world_cfg, chem, brain, cells_batch, spawn_batch, keys, groups):
        assert world_cfg == cfg and chem == "chem_a"
        np.testing.assert_array_equal(keys, [1, 2])
        assert spawn_batch.shape == (2, 2, 3)
        return cells_batch.repeat_interleave(groups)

    def make_rollout(chem_a, chem_b, brain, world_cfg, steps):
        assert chem_a == "chem_a" and chem_b == "chem_b" and world_cfg == cfg and steps == 12
        rollouts.append(id(brain))

        def run(state, genomes, pol, shifts):
            launches.append(len(state))
            np.testing.assert_array_equal(pol, state // 10 - 1)
            np.testing.assert_array_equal(shifts, state // 10 * 2 + 3)
            pre = genomes + state[:, None]
            post = genomes * 2 + pol[:, None] + shifts[:, None]
            alive = torch.full_like(genomes, 12.0)
            return pre, post, alive

        return run

    monkeypatch.setattr(stage2, "build_stage2_cells", cells)
    monkeypatch.setattr(stage2, "build_batched_states", states)
    monkeypatch.setattr(stage2, "make_stage2_rollout", make_rollout)
    return stage2.Stage2Evaluator("chem_a", "chem_b", cfg, steps=12), launches, rollouts


def test_chunk_crosses_seed_boundary_and_aligns_schedule(evaluator, monkeypatch):
    runner, launches, rollouts = evaluator
    monkeypatch.setattr(stage2, "MAX_WORLDS", 3)
    brain = object()
    genomes = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    pre, post, alive = runner.episode_grouped(brain, genomes, SCHEDULES)
    assert launches == [3, 1]
    assert len(rollouts) == 1
    np.testing.assert_array_equal(pre, [[[11, 12], [13, 14]], [[21, 22], [23, 24]]])
    np.testing.assert_array_equal(post, [[[7, 9], [11, 13]], [[10, 12], [14, 16]]])
    np.testing.assert_array_equal(alive, np.full((2, 2, 2), 12.0))


def test_paired_evaluation_matches_single_and_reuses_rollout(evaluator):
    runner, launches, rollouts = evaluator
    brain = object()
    plastic = torch.tensor([[2.0, 4.0], [1.0, 3.0]])
    knockout = torch.zeros_like(plastic)
    pair_plastic, pair_ko = runner.episode_worlds_pair(brain, plastic, knockout, SCHEDULES)
    single_plastic = runner.episode_worlds(brain, plastic, SCHEDULES)
    single_ko = runner.episode_worlds(brain, knockout, SCHEDULES)
    assert pair_plastic == pytest.approx(single_plastic)
    assert pair_ko == pytest.approx(single_ko)
    assert launches == [4, 2, 2]
    assert len(rollouts) == 1


def test_baselines_runs_random_fixed_and_adaptive():
    class Recorder:
        def episode_worlds(self, brain, genomes, schedules):
            assert schedules == SCHEDULES
            if isinstance(brain, stage2.RandomAgent):
                assert genomes.shape == (2, 4)
                return (1.0, 2.0, 12.0)
            if isinstance(brain, stage2.FixedForager):
                assert genomes["cue_a"].shape[:2] == (2, 4)
                return (3.0, 4.0, 12.0)
            assert isinstance(brain, stage2.AdaptiveForager)
            assert genomes["cue_a"].shape[:2] == (2, 4)
            return (5.0, 6.0, 12.0)

    random_pre, random_post, baselines = stage2._baselines(Recorder(), agents=4, eval_seeds=2, eval_schedules=SCHEDULES)
    assert (random_pre, random_post) == (1.0, 2.0)
    assert baselines == {
        "fixed_pre_food": 3.0,
        "fixed_post_food": 4.0,
        "adaptive_pre_food": 5.0,
        "adaptive_post_food": 6.0,
    }


def test_build_summary_handles_zero_baselines_and_best_checkpoint():
    args = Namespace(seed=5, pop=8, gens=2, steps=20, pre_weight=0.25, survival_weight=0.005, init_genome=None)
    ctx = SimpleNamespace(
        args=args,
        agents=4,
        random_pre=0.5,
        random_post=0.0,
        baselines={"fixed_pre_food": 1.0, "fixed_post_food": 1.5, "adaptive_pre_food": 2.0, "adaptive_post_food": 3.0},
    )
    result = StageResult(
        best_payload=(1.0, 6.0, 0.5, 0.0),
        last_payload=(0.5, 2.0, 0.5, 2.0),
        best_gen=0,
        last_best_single=None,
    )
    summary, line = stage2.build_summary(ctx, result, started=0.0)
    assert summary["stage2_pass"] is True
    assert summary["best_gen"] == 0
    assert summary["best_eval_post_plastic"] == 6.0
    assert summary["final_eval_post_plastic"] == 2.0
    assert summary["ratio_vs_knockout"] == "inf"
    assert summary["ratio_vs_random"] == "inf"
    assert "stage2_pass=True" in line and "best_post=6.000" in line
