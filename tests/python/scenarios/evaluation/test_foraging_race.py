"""Tests for Stage 1 paired-race helpers, fitness terms, mutation overrides, and CLI validation."""

from __future__ import annotations

import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.scenarios.evaluation.foraging_race import (
    apply_mutation_overrides,
    stage1_score_matrix,
    survival_stats,
)
from evolutionary_neural_networks.scenarios.stage_common import sensing_body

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


def test_stage1_cli_validates_speed_flags():
    with pytest.raises(SystemExit):
        stage1.parse_args(["--eval-groups", "0"])
    with pytest.raises(SystemExit):
        stage1.parse_args(["--skip-baselines", "--with-knockout"])
