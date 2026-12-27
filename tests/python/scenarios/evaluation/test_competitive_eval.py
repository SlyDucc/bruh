"""Tests for shared-world competitive population validation (#275) and opponent cache invalidation."""

from __future__ import annotations

import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evaluation import competitive as comp
from evolutionary_neural_networks.scenarios.evaluation import foraging
from evolutionary_neural_networks.scenarios.evolution.placement import population_order, slot_order
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    run_stage,
    run_stage_loop,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config


class _SharedWorldProbe:
    """Simulated shared world with finite per-seed food pool divided proportionally by genome tag."""

    def __init__(self, seed_pool: float = 100.0):
        self.seed_pool = seed_pool
        self.calls = []

    def take_stats(self):
        return {"steps_run": 0, "steps_planned": 0}

    def episode(self, brain, grouped_genomes, seed_keys, slot_orders=None):
        del brain
        tags = np.asarray(grouped_genomes["tag"], dtype=np.float32)
        assert tags.shape[0] == 1  # one shared world holding the whole population per seed
        pop = tags.shape[1]
        self.calls.append((tags[0].copy(), [s for s, _ in seed_keys], [np.asarray(o) for o in slot_orders]))
        foods, alives = [], []
        for idx, (_seed, _key) in enumerate(seed_keys):
            # Shared resource pool: higher tag takes a larger share of the SAME finite pool, modulated by seed.
            weights = np.maximum(tags[0] + 1.0, 0.1)
            share = (weights / weights.sum()) * (self.seed_pool + 10.0 * idx)
            foods.append(share.reshape(1, pop))
            alives.append(np.full((1, pop), 5.0 + idx, dtype=np.float32))
        return np.stack(foods), np.stack(alives)


def test_candidate_lookup_matches_all_fields_and_keeps_the_first_identical_genome():
    genomes = {"tag": torch.tensor([3, 4, 4, 4]), "weights": torch.tensor([[2, 1], [1, 2], [2, 1], [2, 1]])}
    target = {"weights": torch.tensor([2, 1]), "tag": torch.tensor(4)}
    assert comp.find_candidate_index(genomes, target) == 2
    with pytest.raises(ValueError, match="not found"):
        comp.find_candidate_index(genomes, {**target, "tag": torch.tensor(5)})


def test_shared_world_config_enables_parallel_actions_for_large_populations():
    base = WorldConfig(grid=Config(32, 16, 32), max_agents=4, physics_ticks=4, fluid_flow=True)
    small = comp.shared_world_config(base, pop=8)
    assert small.max_agents == 8 and small.grid == Config(32, 16, 32) and small.body.parallel_actions is False
    large = comp.shared_world_config(base, pop=64, eval_grid=(64, 16, 64))
    assert large.max_agents == 64 and large.grid == Config(64, 16, 64)
    assert large.body.parallel_actions is True and large.fluid_flow is True


def test_every_genome_appears_once_shares_resources_and_restores_slot_after_shuffle():
    probe = _SharedWorldProbe(seed_pool=100.0)
    pop = 6
    genomes = {"tag": torch.tensor([1.0, 5.0, 2.0, 9.0, 0.0, 4.0])}
    seed_keys = [(10_000, 0), (10_001, 1)]
    out = comp.evaluate_shared_population(
        probe,
        None,
        genomes,
        seed_keys,
        run_seed=7,
        gen=3,
        survival_weight=0.05,
        steps=10,
        candidate_idx=3,  # tag=9.0, highest in the population
        run_knockout=False,
    )
    placed_tags, seeds, slots = probe.calls[0]
    order = population_order(7, 3, pop)
    assert seeds == [10_000, 10_001]
    assert not np.array_equal(order, np.arange(pop))
    np.testing.assert_array_equal(placed_tags, genomes["tag"][order])
    assert sorted(placed_tags.tolist()) == sorted(genomes["tag"].tolist())
    np.testing.assert_array_equal(slots[0], slot_order(7, 3, 10_000, pop))
    np.testing.assert_array_equal(slots[1], slot_order(7, 3, 10_001, pop))
    # Shared pool totals: seed 0 gives 100, seed 1 gives 110 -> mean total = 105 across 6 genomes.
    assert out["eval_pop_food_mean"] == pytest.approx(105.0 / pop)
    assert out["eval_food_plastic"] == pytest.approx(out["eval_pop_food_best"])
    assert out["eval_competitive_rank"] == pytest.approx(1.0)
    assert out["eval_alive_frac"] == pytest.approx(0.55)
    assert out["eval_pop_alive_frac"] == pytest.approx(0.55)
    assert "eval_food_knockout" not in out

    # Candidate with lowest tag (index 4, tag=0.0) gets rank 0.0 and strictly less food.
    worst = comp.evaluate_shared_population(
        probe,
        None,
        genomes,
        seed_keys,
        run_seed=7,
        gen=3,
        survival_weight=0.05,
        steps=10,
        candidate_idx=4,
        run_knockout=False,
    )
    assert worst["eval_competitive_rank"] == pytest.approx(0.0)
    assert worst["eval_food_plastic"] < out["eval_food_plastic"]


@pytest.mark.parametrize(
    "selection, food_weight, expected_rank", [("memory", 0.0, 1.0), ("memory", 1.0, 0.0), ("generation", 0.0, 0.0)]
)
def test_shared_foodless_survivor_outranks_eater_only_in_survival_memory(selection, food_weight, expected_rank):
    class SurvivalProbe(_SharedWorldProbe):
        def episode(self, brain, grouped_genomes, seed_keys, slot_orders=None):
            return grouped_genomes["food"].numpy()[None], grouped_genomes["alive"].numpy()[None]

    args = SimpleNamespace(
        seed=7,
        steps=10,
        selection=selection,
        food_weight=food_weight,
        survival_weight=0.05,
        run_knockout=False,
        holdout_every_eval=True,
        eval_mode="shared",
    )
    ctx = SimpleNamespace(
        args=args,
        brain=None,
        shared_evaluator=SurvivalProbe(),
        eval_pairs=[(10_000, 0)],
        holdout_pairs=[(31_000, 0)],
        random_food=None,
    )
    genomes = {"food": torch.tensor([0.0, 100.0]), "alive": torch.tensor([10.0, 2.0])}
    result = foraging.evaluate_best(ctx, 0, None, genomes, candidate_idx=0)
    for prefix in ("eval", "holdout"):
        assert result.row_updates[f"{prefix}_competitive_rank"] == expected_rank
        assert result.row_updates[f"{prefix}_food_plastic"] == 0.0
        assert result.row_updates[f"{prefix}_pop_food_best"] == 100.0


@pytest.mark.parametrize("elites", [2, 4])
def test_shared_mode_evaluates_new_placements_even_when_the_candidate_is_unchanged(elites):
    """Both new opponents and new spawn permutations can change a candidate's score."""
    eval_gens = []
    steady_scores = [[0.9, 0.8, 0.2, 0.1]] * 3  # slot 0 leads every generation

    def run_mode(eval_mode: str):
        eval_gens.clear()
        writer = SimpleNamespace(
            reserve=lambda: None, append_row=lambda r: None, save_checkpoint=lambda *a: None, save_final=lambda *a: None
        )
        run_stage_loop(
            args=RunOptions(
                seed=0, pop=4, gens=3, eval_every=1, elites=elites, mut_std=0.0, selection="memory", eval_mode=eval_mode
            ),
            brain_cfg=matter_brain_config(),
            mutate_fn=lambda key, genome, std: {**genome, "tag": genome["tag"] + 10.0},
            genomes={
                "tag": torch.arange(4, dtype=torch.float32),
                "node_mask": torch.ones((4, 2)),
                "conn_mask": torch.ones((4, 2, 3)),
            },
            writer=writer,
            started=0.0,
            train_step=lambda gen, genomes: (np.asarray(steady_scores[gen], np.float32), {}),
            evaluate_best=lambda gen, best, genomes: (
                eval_gens.append(gen),
                CheckpointOutcome({"eval_food_plastic": float(best["tag"])}, (float(best["tag"]),), (1.0, None), {}),
            )[1],
            format_row=lambda row: "",
            h_max=1,
            n_out=1,
        )
        return list(eval_gens)

    assert run_mode("clone") == [0]  # same candidate, no opponents -> reused in gens 1 and 2
    assert run_mode("shared") == [0, 1, 2]


@pytest.mark.parametrize("every_eval", [False, True])
def test_identical_genomes_score_the_selected_slot_on_validation_and_holdout(every_eval):
    """Every genome is identical. Each spawn carries a different food score."""
    args = RunOptions(
        seed=7, gens=1, eval_every=1, elites=1, mut_std=0.0, pop=4, eval_mode="shared", holdout_every_eval=every_eval
    )

    class SpawnScores(_SharedWorldProbe):
        def episode(self, brain, grouped_genomes, seed_keys, slot_orders=None):
            food = np.asarray(slot_orders, np.float32)[:, None, :] + 1
            return food, np.ones_like(food)

    ctx = SimpleNamespace(
        args=args,
        genomes={"node_mask": torch.ones((4, 2)), "conn_mask": torch.ones((4, 2, 3))},
        brain=None,
        brain_cfg=None,
        h_max=1,
        mutate=None,
        shared_evaluator=SpawnScores(),
        eval_pairs=[(10_000, 0)],
        holdout_pairs=[(31_000, 0)],
        random_food=None,
        random_name="skipped",
        reactive_food=None,
        blind_food=None,
        baseline_timings={},
    )
    entry = Path(__file__).resolve().parents[4] / "experiments/evolve/stage1.py"
    spec = replace(
        runpy.run_path(str(entry))["STAGE"],
        setup=lambda _: ctx,
        train_step=lambda *_: (np.arange(4.0), {}),
        format_row=str,
        n_out=1,
    )
    writer = Mock()
    run_stage(spec, args, writer)
    summary = writer.write_summary.call_args.args[0]
    winner = np.flatnonzero(population_order(args.seed, 0, 4) == 3)[0]
    assert summary["best_eval_food_plastic"] == slot_order(args.seed, 0, 10_000, 4)[winner] + 1
    assert summary["best_holdout_food_plastic"] == slot_order(args.seed, 0, 31_000, 4)[winner] + 1


def test_shared_mode_evaluate_best_and_end_holdout_retain_winning_population(monkeypatch):
    """In shared mode, end-of-run holdout scores the winning generation's population (not only final gen)."""
    probe = _SharedWorldProbe(seed_pool=100.0)
    monkeypatch.setattr(comp, "learning_off", lambda g: {**g, "tag": g["tag"] * 0.0})
    args = SimpleNamespace(
        seed=5,
        agents_per_world=2,
        pop=4,
        gens=3,
        steps=10,
        survival_weight=0.05,
        run_knockout=True,
        holdout_every_eval=False,
        eval_mode="shared",
        init_genome=None,
    )
    ctx = SimpleNamespace(
        args=args,
        brain=None,
        brain_cfg=matter_brain_config(),
        groups=2,
        evaluator=probe,
        shared_evaluator=probe,
        eval_pairs=[(foraging.EVAL_SEED_BASE, 0)],
        holdout_pairs=foraging.holdout_pairs(2),
        random_food=1.0,
        random_name="random",
        blind_food=1.0,
        reactive_food=2.0,
        baseline_timings={},
    )
    genomes = {"tag": torch.tensor([1.0, 8.0, 2.0, 3.0])}
    best_single = {"tag": torch.tensor(8.0)}
    outcome = foraging.evaluate_best(ctx, 1, best_single, genomes)
    assert outcome.row_updates["eval_competitive_rank"] == pytest.approx(1.0)
    assert outcome.row_updates["eval_food_knockout"] < outcome.row_updates["eval_food_plastic"]
    assert len(probe.calls) == 2  # validation plastic + knockout; zero holdout calls during selection
    assert all(seeds == [foraging.EVAL_SEED_BASE] for _, seeds, _ in probe.calls)

    # Now finalize runs holdout once on the retained winning population.
    from evolutionary_neural_networks.scenarios.runner.stage_runner import StageResult

    result = StageResult(
        best_payload=outcome.payload,
        last_payload=outcome.payload,
        best_gen=1,
        last_best_single=best_single,
        best_single=best_single,
        best_genomes=genomes,
        best_idx=1,
        best_meta=outcome.checkpoint_meta,
    )
    finalized = foraging.finalize(ctx, result, writer=None)
    assert finalized.holdout_outcome is not None
    assert finalized.holdout_outcome["holdout_competitive_rank"] == pytest.approx(1.0)
    assert finalized.holdout_outcome["holdout_food_knockout"] < finalized.holdout_outcome["holdout_food_plastic"]
    summary, _line = foraging.build_summary(ctx, finalized, started=0.0)
    assert summary["eval_mode"] == "shared" and summary["eval_competitive_rank"] == pytest.approx(1.0)
    assert summary["holdout_schedule"] == "end" and summary["stage1_pass"] is True
