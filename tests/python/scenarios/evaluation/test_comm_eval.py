"""Check Stage C1 comm evaluator alignment, causal arms, separate brains, and scoring with a scripted rollout."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evaluation import comm as comm_eval
from evolutionary_neural_networks.scenarios.runner.stage_runner import StageResult
from evolutionary_neural_networks.scenarios.stage_common import random_population
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import tree_map

SCHEDULES = [(10, 0, 0, torch.tensor(1)), (20, 1, 1, torch.tensor(2))]


@dataclass
class _FakeBodies:
    facing: object

    def replace(self, **kwargs):
        return _FakeBodies(facing=kwargs.get("facing", self.facing))


@dataclass
class _FakeState:
    cells: object
    bodies: _FakeBodies

    def replace(self, **kwargs):
        return _FakeState(cells=kwargs.get("cells", self.cells), bodies=kwargs.get("bodies", self.bodies))


@pytest.fixture
def evaluator(monkeypatch):
    rollouts = []
    seen_cfgs = []

    def build_cells(grid, chem, seed, side, food_side):
        assert chem == "comm_chem"
        meta = {"init_facing": np.array([side, food_side], dtype=np.int32), "west_mask": seed, "east_mask": side}
        return torch.tensor(seed), np.zeros((2, 3), dtype=np.int32), meta

    def states(world_cfg, chem, b_state, cells_batch, spawn_batch, keys, groups):
        assert chem == "comm_chem"
        seen_cfgs.append(world_cfg)
        return _FakeState(cells=cells_batch.repeat_interleave(groups), bodies=_FakeBodies(facing=None))

    def make_rollout(chem, scout, listener, cfg, steps_per_trial, trials):
        assert chem == "comm_chem" and steps_per_trial == 10 and trials == 2
        rollouts.append((id(scout), id(listener), cfg.body.allow_signal, cfg.body.allow_hear))

        def run(state, s_gen, l_gen, west, east, food0, rng_keys):
            np.testing.assert_array_equal(west, state.cells)
            np.testing.assert_array_equal(east, state.cells // 10 - 1)
            np.testing.assert_array_equal(food0, state.cells // 10 - 1)
            np.testing.assert_array_equal(rng_keys, np.repeat([1, 2], 2))  # genomes of one world share its food sides
            n = len(state.cells)
            scale = float(cfg.body.allow_signal and cfg.body.allow_hear)
            food = np.full(n, 2.0 + 4.0 * scale, dtype=np.float32)
            alive = np.full((n, 2), 10.0, dtype=np.float32)
            sides = np.stack([food0, 1 - food0], axis=-1)
            sig = np.stack([sides, 1 - sides], axis=-1).astype(np.float32)
            tcorr = np.full((n, 2), scale > 0, dtype=bool)
            return food, alive, sig, None, None, tcorr, None, sides

        return run

    monkeypatch.setattr(comm_eval.comm, "comm_chem", lambda c: "comm_chem")
    monkeypatch.setattr(comm_eval.comm, "build_comm_cells", build_cells)
    monkeypatch.setattr(comm_eval.comm, "make_comm_rollout", make_rollout)
    monkeypatch.setattr(
        comm_eval.comm, "signal_mutual_info_bits", lambda sig, sides: 0.5 * (sig[..., 0] == sides).all()
    )
    monkeypatch.setattr(comm_eval.sc, "build_batched_states", states)
    return comm_eval.CommEvaluator("base", Config(14, 10, 14), steps=10, trials=2, physics_ticks=1), rollouts, seen_cfgs


def test_comm_evaluator_reuses_configs_and_separates_causal_arms(evaluator):
    runner, rollouts, seen_cfgs = evaluator
    scout, listener = object(), object()
    active_1 = runner.episode(SCHEDULES, 2, listener, listener, {}, scout, {}, allow_signal=True, allow_hear=True)
    active_2 = runner.episode(SCHEDULES, 2, listener, listener, {}, scout, {}, allow_signal=True, allow_hear=True)
    muted = runner.episode(SCHEDULES, 2, listener, listener, {}, scout, {}, allow_signal=False, allow_hear=True)
    deaf = runner.episode(SCHEDULES, 2, listener, listener, {}, scout, {}, allow_signal=True, allow_hear=False)
    assert seen_cfgs[0] is seen_cfgs[1]
    assert seen_cfgs[2].body.allow_signal is False and seen_cfgs[2].body.allow_hear is True
    assert seen_cfgs[3].body.allow_signal is True and seen_cfgs[3].body.allow_hear is False
    assert len(rollouts) == 3
    assert active_1["food"] == active_2["food"] == 6.0
    assert muted["food"] == deaf["food"] == 2.0
    assert active_1["choice_accuracy"] == 1.0 and muted["choice_accuracy"] == 0.0
    assert active_1["signal_mi_bits"] == 0.5 and active_1["alive_steps"] == 20.0


def test_training_fitness_pays_for_correct_choices():
    """Genomes that never reach a fruit still differ by their correct first entries."""
    correct = np.array([[1, 1], [0, 1], [1, 0], [0, 0]], dtype=bool)  # two worlds of two genomes, two trials each
    out = {"group_food": np.zeros(4), "alive": np.zeros((4, 2)), "trial_correct": correct}
    args = Namespace(seed=0, seeds=2, pop=2, mode="coev", survival_weight=0.0, choice_weight=20.0)
    ctx = SimpleNamespace(
        args=args, brain=None, scout_brain=None, evaluator=SimpleNamespace(episode=lambda *_args: out)
    )
    fitness, row = comm_eval.train_step(ctx, 0, {"g": torch.zeros((2, 1))})
    np.testing.assert_allclose(fitness, [30.0, 10.0])
    assert row["train_correct_frac"] == 0.5


def test_checkpoint_key_and_judge_pass_bars():
    active = {"food": 6.0, "signal_mi_bits": 0.40, "choice_accuracy": 0.80}
    muted = {"food": 3.0}
    deaf = {"food": 3.0}
    ko = {"food": 4.0}
    assert comm_eval.judge_pass(active, muted, deaf, ko) is True
    assert comm_eval.judge_pass(active, {"food": 5.0}, deaf, ko) is False
    assert comm_eval.judge_pass({**active, "signal_mi_bits": 0.29}, muted, deaf, ko) is False
    assert comm_eval.judge_pass({**active, "choice_accuracy": 0.74}, muted, deaf, ko) is False
    assert comm_eval.judge_pass(active, muted, deaf, {"food": 6.0}) is False
    k_pass = comm_eval.checkpoint_key(active, muted, deaf, ko)
    k_mi = comm_eval.checkpoint_key({**active, "choice_accuracy": 0.5}, muted, deaf, ko)
    k_fail = comm_eval.checkpoint_key({**active, "signal_mi_bits": 0.1, "food": 50.0}, muted, deaf, ko)
    assert k_pass > k_mi > k_fail


def test_build_summary_includes_flip_for_listener_and_omits_for_coev(monkeypatch):
    def make_arm(food, acc=0.8, mi=0.4):
        return {
            "food": food,
            "alive_steps": 20.0,
            "choice_accuracy": acc,
            "signal_mi_bits": mi,
            "trial_correct": np.array([[1.0, 0.5], [1.0, 0.5]]),
        }

    arms = {
        "active": make_arm(6.0),
        "muted": make_arm(2.0),
        "deaf": make_arm(2.0),
        "knockout": make_arm(3.0),
        "random": make_arm(1.0),
    }
    calls = []

    def fake_eval_single(ctx, genome, schedules, with_random=False, flip=False):
        assert genome == {"g": 2}, "the final arms must score the saved best genome"
        calls.append((with_random, flip))
        return arms

    monkeypatch.setattr(comm_eval, "_eval_single", fake_eval_single)
    monkeypatch.setattr(comm_eval, "learning_off", lambda g: g)
    result = StageResult(
        best_payload=arms, last_payload=arms, best_gen=0, last_best_single={"g": 1}, best_single={"g": 2}
    )

    for mode in ("listener", "coev"):
        calls.clear()
        args = Namespace(mode=mode, seed=0, pop=4, gens=2, steps=20, trials=2, init_genome=None)
        ctx = SimpleNamespace(args=args, eval_schedules=SCHEDULES)
        summary, line = comm_eval.build_summary(ctx, result, started=0.0)
        assert summary["comm_pass"] is True and summary["val_pass"] is True
        assert ("flip_trial_accuracy_plastic" in summary) is (mode == "listener")
        assert calls == ([(True, False), (False, True), (False, True)] if mode == "listener" else [(True, False)])
        assert "comm_pass=True" in line


@pytest.mark.parametrize(
    "saved",
    [
        {},
        {"retina_out_channels": 4},
        {"retina_out_channels": 4, "retina_evolve": True},
        {"salience_far_heads": 2, "salience_near_heads": 2},
        {"mut_add_conn": 0.5},
        {"synapse_levels": 15, "synapse_slots": 128},
        {"scalar_inputs": 20, "n_outputs": 14, "mut_add_conn": 0.5},
    ],
    ids=lambda saved: "-".join(saved) or "default",
)
def test_warm_start_keeps_the_saved_brain_settings(saved) -> None:
    """A genome from an earlier stage gets the two signal inputs and output, and keeps every other setting."""

    def first(cfg):
        return tree_map(lambda x: x[0], random_population(GrowingBrain(cfg), 1, 0))

    loaded = matter_brain_config(**saved)
    genome, cfg = comm_eval._maybe_upgrade(first(loaded), loaded, rng.key(0))
    assert cfg == matter_brain_config(**{**saved, "scalar_inputs": 20, "n_outputs": 14})
    assert tree_map(np.shape, genome) == tree_map(np.shape, first(cfg))
