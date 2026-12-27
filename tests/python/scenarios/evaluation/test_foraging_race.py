"""Tests for Stage 1 paired-race helpers, fitness terms, mutation overrides, and CLI validation."""

from __future__ import annotations

import importlib.util
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evaluation import foraging
from evolutionary_neural_networks.scenarios.evaluation.foraging_race import (
    apply_mutation_overrides,
    stage1_score_matrix,
    survival_stats,
)
from evolutionary_neural_networks.scenarios.evolution.selection import GenerationSelection
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions
from evolutionary_neural_networks.scenarios.stage_common import sensing_body, train_worlds
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig

STAGE1_PATH = Path(__file__).resolve().parents[4] / "experiments/evolve/stage1.py"
_SPEC = importlib.util.spec_from_file_location("stage1_cli_test", STAGE1_PATH)
assert _SPEC is not None and _SPEC.loader is not None
stage1 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(stage1)


def test_stage1_score_matrix_default_and_survival_cost_modes():
    food = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    alive = np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float32)
    hidden = np.array([10.0, 20.0], dtype=np.float32)

    default_args = Namespace(pop=2, steps=4000, food_weight=1.0, survival_weight=0.05, neuron_cost=0.0)
    np.testing.assert_allclose(stage1_score_matrix(food, alive, hidden, default_args), food + 0.05 * alive)

    surv_args = Namespace(pop=2, steps=4000, food_weight=0.0, survival_weight=1.0, neuron_cost=0.0005)
    expected = alive / 4000.0 - 0.0005 * hidden[None, :]
    np.testing.assert_allclose(stage1_score_matrix(food, alive, hidden, surv_args), expected)


def test_neuron_cost_tie_keeps_the_same_checkpoint_and_elite():
    args = Namespace(pop=2, steps=4000, food_weight=0.0, survival_weight=1.0, neuron_cost=0.0005)
    config = matter_brain_config(hidden_max=1)
    nodes = config.n_outputs + 1
    genomes = {
        "node_mask": torch.ones((2, nodes)),
        "conn_mask": torch.zeros((2, nodes, nodes + 1)),
    }
    genomes["node_mask"][0, 0] = 0
    genomes["conn_mask"][:, -1, 0] = 1
    # The second genome survives two more steps and pays exactly two steps for its hidden neuron.
    alive = np.array([[[27.0], [29.0]]], dtype=np.float32)
    ctx = SimpleNamespace(brain_cfg=config)
    _, _, scores = foraging._non_race_fitness(ctx, args, genomes, np.zeros_like(alive), alive)
    assert GenerationSelection().candidate(scores)[0] == 0
    np.testing.assert_array_equal(scores, np.full(2, 27 / 4000, np.float32), strict=True)


def test_apply_mutation_overrides_and_survival_stats():
    base = matter_brain_config()
    args = Namespace(mut_add_conn=0.02, mut_del_conn=None, mut_add_neuron=0.01, mut_del_neuron=None)
    updated = apply_mutation_overrides(base, args)
    assert updated.mut_add_conn == 0.02
    assert updated.mut_del_conn == base.mut_del_conn
    assert updated.mut_add_neuron == 0.01
    assert updated.mut_del_neuron == base.mut_del_neuron

    alive = np.array([[[100.0, 100.0]], [[200.0, 200.0]], [[500.0, 500.0]]])
    stats = survival_stats(alive, steps=1000, prefix="eval")
    assert stats["eval_alive_frac"] == pytest.approx((100 + 200 + 500) / 3 / 1000)
    assert stats["eval_alive_p50"] == pytest.approx(200.0)
    assert stats["eval_alive_p90"] == pytest.approx(440.0)


def test_sensing_body_initial_energy_override():
    assert sensing_body({}).initial_energy == BodyConfig().initial_energy
    assert sensing_body({"initial_energy": 50.0}).initial_energy == 50.0


def test_stage1_cli_accepts_and_validates_v4b_flags():
    args = stage1.parse_args(
        [
            "--initial-energy",
            "50",
            "--extra-food-density",
            "0.03",
            "--food-weight",
            "0",
            "--survival-weight",
            "1",
            "--neuron-cost",
            "0.0005",
            "--mut-add-conn",
            "0.02",
            "--mut-del-conn",
            "0.02",
            "--mut-add-neuron",
            "0.01",
            "--mut-del-neuron",
            "0.01",
            "--seeds",
            "8",
            "--finalists",
            "16",
            "--finalist-seeds",
            "32",
            "--champ-se-gate",
            "2.5",
            "--min-swap-worlds",
            "96",
            "--checkpoint-metric",
            "alive",
        ]
    )
    assert args.initial_energy == 50.0
    assert args.extra_food_density == 0.03
    assert args.finalists == 16 and args.finalist_seeds == 32
    assert args.checkpoint_metric == "alive"

    with pytest.raises(SystemExit):
        stage1.parse_args(["--finalists", "16"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--finalists", "16", "--finalist-seeds", "8", "--selection", "memory"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--initial-energy", "0"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--neuron-cost", "-0.1"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--mut-add-conn", "1.5"])


def test_stage1_paired_race_smoke_cpu():
    rc = stage1.main(
        [
            "--pop",
            "8",
            "--agents-per-world",
            "4",
            "--elites",
            "2",
            "--seeds",
            "1",
            "--finalists",
            "8",
            "--finalist-seeds",
            "2",
            "--min-swap-worlds",
            "2",
            "--eval-seeds",
            "1",
            "--eval-every",
            "1",
            "--gens",
            "2",
            "--steps",
            "10",
            "--grid",
            "8",
            "8",
            "8",
            "--initial-energy",
            "50",
            "--extra-food-density",
            "0.03",
            "--food-weight",
            "0",
            "--survival-weight",
            "1",
            "--neuron-cost",
            "0.0005",
            "--mut-std",
            "0.005",
            "--mut-add-conn",
            "0.02",
            "--mut-del-conn",
            "0.02",
            "--mut-add-neuron",
            "0.01",
            "--mut-del-neuron",
            "0.01",
            "--checkpoint-metric",
            "alive",
            "--eval-groups",
            "1",
            "--skip-baselines",
            "--no-write",
        ]
    )
    assert rc == 0


def test_stage1_cli_defaults_to_alive_only_for_survival_memory():
    memory = ["--selection", "memory"]
    survival = [*memory, "--food-weight", "0"]
    worlds = SimpleNamespace(
        episode=lambda *_: (np.full((1, 1, 4), 90.0), np.full((1, 1, 4), 75.0)),
        take_stats=lambda: {"steps_planned": 0, "steps_run": 0},
    )
    ctx = SimpleNamespace(
        evaluator=worlds, brain=None, groups=1, eval_pairs=[(10000, 0)], holdout_pairs=(), random_food=0
    )
    for flags, metric, key in [([], "alive", 0.75), (["--checkpoint-metric", "food"], "food", 90.0)]:
        ctx.args = stage1.parse_args([*survival, "--steps", "100", *flags])
        assert ctx.args.checkpoint_metric == metric
        outcome = foraging.evaluate_best(ctx, 0, {"tag": torch.tensor(1.0)}, None)
        assert outcome.key == (key,)
    assert stage1.parse_args(memory).checkpoint_metric == "food"
    assert stage1.parse_args(["--food-weight", "0"]).checkpoint_metric == "food"


@pytest.mark.parametrize("weight", ["0", "-1", "nan", "inf"])
def test_stage1_cli_requires_positive_finite_weight_for_survival_memory(weight):
    with pytest.raises(SystemExit):
        stage1.parse_args(["--selection", "memory", "--food-weight", "0", "--survival-weight", weight])


def test_stage1_cli_validates_speed_flags():
    with pytest.raises(SystemExit):
        stage1.parse_args(["--eval-groups", "0"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--skip-baselines", "--with-knockout"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--paired-gate", "--finalists", "16", "--finalist-seeds", "8"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--paired-gate", "--selection", "memory"])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--paired-gate", "--resume-population", "pop.npz"], "do not support --resume-population"),
        (["--finalists", "16", "--finalist-seeds", "8", "--resume-population", "pop.npz"], "do not support"),
        (["--paired-gate", "--pop", "8", "--elites", "8"], "--pop greater than --elites"),
        (["--selection", "memory", "--food-weight", "2"], "require --selection generation"),
        (["--selection", "memory", "--neuron-cost", "1"], "require --selection generation"),
        (["--selection", "memory", "--food-weight", "0", "--neuron-cost", "1"], "require --selection generation"),
    ],
)
def test_stage1_cli_refuses_options_that_would_be_ignored(capsys, argv, message):
    with pytest.raises(SystemExit):
        stage1.parse_args(argv)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("race", "flag", "minimum"),
    [
        (["--paired-gate"], "--seeds", 16),
        (["--paired-gate", "--min-swap-worlds", "4"], "--seeds", 4),
        (["--finalists", "16", "--seeds", "32"], "--finalist-seeds", 16),
    ],
)
def test_single_elite_needs_enough_worlds_for_a_swap_in_one_generation(capsys, race, flag, minimum):
    with pytest.raises(SystemExit):
        stage1.parse_args([*race, "--elites", "1", flag, str(minimum - 1)])
    assert f"{flag} {minimum}" in capsys.readouterr().err
    assert stage1.parse_args([*race, "--elites", "1", flag, str(minimum)]).elites == 1
    assert stage1.parse_args([*race, "--elites", "2", flag, "1"]).elites == 2


def test_skipped_baselines_leave_the_controls_empty(monkeypatch):
    monkeypatch.setattr(foraging, "_baselines", lambda *_: pytest.fail("baselines ran"))
    ctx = stage1._setup(
        RunOptions(
            seed=0,
            gens=1,
            eval_every=1,
            elites=1,
            mut_std=0.05,
            pop=4,
            agents_per_world=2,
            steps=2,
            eval_seeds=1,
            grid=(8, 8, 8),
            skip_baselines=True,
        )
    )
    assert ctx.random_food is None and ctx.blind_food is None and ctx.reactive_food is None
    result = SimpleNamespace(
        last_payload=(1.0, None), best_payload=(1.0, None), best_gen=0, best_meta=None, holdout_outcome=None
    )
    summary, line = foraging.build_summary(ctx, result, 0.0)
    assert summary["stage1_pass"] is None and summary["blind_food"] is None and summary["ratio_vs_random"] is None
    assert "random=skipped blind=skipped" in line


def test_stage1_single_rollout_paired_gate_smoke_cpu():
    rc = stage1.main(
        [
            "--pop",
            "8",
            "--agents-per-world",
            "4",
            "--elites",
            "2",
            "--seeds",
            "2",
            "--paired-gate",
            "--min-swap-worlds",
            "4",
            "--eval-seeds",
            "1",
            "--eval-every",
            "1",
            "--eval-groups",
            "1",
            "--skip-baselines",
            "--gens",
            "2",
            "--steps",
            "10",
            "--grid",
            "8",
            "8",
            "8",
            "--food-weight",
            "2.0",
            "--survival-weight",
            "1.0",
            "--neuron-cost",
            "2.0",
            "--checkpoint-metric",
            "alive",
            "--no-write",
        ]
    )
    assert rc == 0


def test_train_step_race_rotates_worlds_to_match_replay(monkeypatch):
    seen = {}

    def fake_placed(ctx, gen, genomes, screen_pairs):
        seen["screen"] = screen_pairs
        return np.ones((len(screen_pairs), 1, 2), dtype=np.float32), np.full((len(screen_pairs), 1, 2), 10.0)

    def fake_race(ctx, gen, genomes, fin_pairs, food, alive):
        seen["fin"] = fin_pairs
        return np.zeros(2, dtype=np.float32), {"champ_age": 1}

    monkeypatch.setattr(foraging, "_placed_episode", fake_placed)
    monkeypatch.setattr(foraging, "run_stage1_race", fake_race)
    args = Namespace(seed=5, seeds=2, finalist_seeds=3, steps=20)
    stats = {"steps_planned": 0, "steps_run": 0}
    ctx = SimpleNamespace(args=args, evaluator=SimpleNamespace(take_stats=lambda: stats), paired_race=object())
    foraging.train_step(ctx, gen=1, genomes=None)
    expected = train_worlds(5, 1, 2, 3, foraging.TRAIN_SEED_MOD)
    assert [s for s, _ in seen["screen"]] == [s for s, _ in expected[:2]]
    assert [s for s, _ in seen["fin"]] == [s for s, _ in expected[2:]]


def test_evaluate_best_alive_metric_works_with_knockout(monkeypatch):
    class FakeEvaluator:
        def take_stats(self):
            return {"steps_planned": 0, "steps_run": 0}

        def episode_pair_food_alive(self, brain, plastic, knockout, pairs):
            return 12.0, 4.0, np.full((len(pairs), 1, 2), 300.0, dtype=np.float32)

    monkeypatch.setattr(foraging, "learning_off", lambda g: g)
    args = Namespace(
        seed=0,
        steps=1000,
        agents_per_world=2,
        eval_mode="clone",
        eval_groups=1,
        run_knockout=True,
        holdout_every_eval=False,
        checkpoint_metric="alive",
    )
    single = {"node_mask": torch.ones((2,))}
    ctx = SimpleNamespace(
        args=args,
        brain=None,
        evaluator=FakeEvaluator(),
        groups=2,
        eval_pairs=[(10_000, rng.key(0)), (10_001, rng.key(1))],
        holdout_pairs=(),
        random_food=2.0,
    )
    outcome = foraging.evaluate_best(ctx, gen=0, best_single=single, genomes=None)
    assert outcome.row_updates["eval_food_plastic"] == 12.0
    assert outcome.row_updates["eval_food_knockout"] == 4.0
    assert outcome.row_updates["eval_alive_frac"] == pytest.approx(0.3)
    assert outcome.key == (pytest.approx(0.3),)


def test_paired_gate_runs_with_a_brain_of_fixed_size():
    argv = ["--smoke", "--architecture", "gru", "--paired-gate", "--skip-baselines", "--no-write"]
    assert stage1.main(argv) == 0
    for option in ("--neuron-cost", "--mut-add-conn"):
        with pytest.raises(ValueError, match="fixed size"):
            stage1.main([*argv, option, "0.5"])
