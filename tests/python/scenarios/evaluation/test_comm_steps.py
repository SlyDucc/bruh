"""Check how the communication stage scores genomes, sets its control arms, and judges the final worlds."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import comm
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions, StageResult

VAL, EVAL = [(1, 0, 0, None)] * 2, [(2, 0, 1, None)] * 2
ARMS = {"active": (7.0, True, True), "muted": (7.0, False, True), "deaf": (7.0, True, False)}
ARMS["knockout"] = (-7.0, True, True)


class _Evaluator:
    """Record each call. The active arm eats 9 in the worlds of `good`, and every other arm eats 1."""

    def __init__(self, good=None):
        self.good, self.calls = good, []

    def episode(self, scheds, groups, _state, _brain, genomes, _scout, _scout_genomes, signal, hear):
        self.calls.append((scheds, genomes, signal, hear))
        worlds = len(scheds) * groups
        if groups > 1:
            food = np.arange(float(worlds))
            return {"group_food": food, "alive": np.stack([food, food], 1), "trial_correct": np.zeros((worlds, 1))}
        active = scheds is self.good and genomes and genomes["tag"][0] > 0 and signal and hear
        score = {"food": 9.0 if active else 1.0, "alive_steps": 5.0, "choice_accuracy": 1.0, "signal_mi_bits": 1.0}
        return {**score, "trial_correct": np.ones((worlds, 1))}


def _ctx(good=None):
    args = RunOptions(
        seed=5, gens=9, eval_every=1, elites=1, mut_std=0.0, pop=3, seeds=2, survival_weight=0.1, mode="coev"
    )
    evaluator = _Evaluator(good)
    scout = SimpleNamespace(default_params=lambda: {"tag": torch.tensor(0.0)})
    return SimpleNamespace(
        args=args, brain=None, evaluator=evaluator, scout_brain=scout, val_schedules=VAL, eval_schedules=EVAL
    )


def test_fitness_belongs_to_the_genome_and_counts_survival():
    ctx = _ctx()
    fitness, _row = comm.train_step(ctx, 3, {"tag": torch.arange(3.0)})
    np.testing.assert_array_equal(ctx.evaluator.calls[0][1]["tag"], [0, 1, 2, 0, 1, 2])
    food = np.array([1.5, 2.5, 3.5])  # Worlds 0 to 2 hold the genomes at the first seed, 3 to 5 at the second.
    np.testing.assert_allclose(fitness, food + 0.1 * 2 * food)


def test_the_food_side_alternates_between_worlds_and_generations():
    ctx = _ctx()
    for gen in (3, 4):
        comm.train_step(ctx, gen, {"tag": torch.arange(3.0)})
    assert [[side for _seed, _turn, side, _key in call[0]] for call in ctx.evaluator.calls] == [[1, 0], [0, 1]]


@pytest.fixture
def knockout(monkeypatch):
    """Make the knockout of a genome the one with the negative tag."""
    monkeypatch.setattr(comm, "learning_off", lambda genome: {"tag": -genome["tag"]})


def test_each_control_arm_removes_one_cause(knockout):
    ctx = _ctx(good=VAL)
    outcome = comm.evaluate_best(ctx, 3, {"tag": torch.tensor(7.0)}, None)
    calls = [(float(genomes["tag"][0]), signal, hear) for _scheds, genomes, signal, hear in ctx.evaluator.calls]
    assert dict(zip(outcome.payload, calls, strict=True)) == ARMS
    assert all(call[0] is VAL for call in ctx.evaluator.calls)
    assert outcome.key == (True, True, 9.0)


@pytest.mark.parametrize("good", [VAL, EVAL])
def test_the_final_verdict_reads_the_final_worlds(knockout, good):
    ctx = _ctx(good)
    best = {"tag": torch.tensor(7.0)}
    arms = comm.evaluate_best(ctx, 3, best, None).payload
    result = StageResult(best_payload=arms, last_payload=arms, best_gen=3, last_best_single=best, best_single=best)
    summary, _line = comm.build_summary(ctx, result, 0.0)
    assert (summary["comm_pass"], summary["val_pass"]) == (good is EVAL, good is VAL)


def test_setup_keeps_validation_and_final_worlds_apart(monkeypatch):
    monkeypatch.setattr(comm, "CommEvaluator", lambda *args, **options: None)
    monkeypatch.setattr(comm, "stage_context", lambda *args, **fields: SimpleNamespace(**fields))
    ctx = comm.setup(replace(_ctx().args, val_seeds=4, eval_seeds=3), None)
    tasks = comm.comm
    assert [seed for seed, *_ in ctx.val_schedules] == [tasks.VAL_SEED_BASE + i for i in range(4)]
    assert [seed for seed, *_ in ctx.eval_schedules] == [tasks.EVAL_SEED_BASE + i for i in range(3)]
    assert tasks.TRAIN_SEED_MOD <= tasks.EVAL_SEED_BASE < tasks.VAL_SEED_BASE
