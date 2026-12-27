"""Check how Stages 2 to 4 turn rollout results into fitness, controls, and held-out schedules."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation import building, stage2, stage3
from evolutionary_neural_networks.scenarios.runner.stage_runner import RunOptions

FOOD = np.arange(16.0).reshape(4, 2, 2)  # (seeds, groups, agents)
SOLO_FOOD = np.arange(16.0).reshape(4, 4, 1)


class _Evaluator:
    """Record each call and return fixed results. The knockout genome is the one with a zero tag."""

    task = building.DAM

    def __init__(self, *args):
        self.schedules, self.calls = None, []

    def episode_grouped(self, brain, genomes, schedules):
        self.schedules = schedules
        if genomes["tag"].shape == (2, 2):
            return FOOD, 10 * FOOD, 100 + FOOD
        return SOLO_FOOD, 100 + SOLO_FOOD, np.ones((4, 4, 6))

    def _result(self, genomes, allowed=True):
        self.calls.append((float(genomes["tag"].max()), allowed))
        food = float(genomes["tag"].max()) + 10 * allowed
        if isinstance(self.task, str):
            return food, food + 0.5, 1.0
        return {name: food for name in (*stage3.FLAG_NAMES, *_BUILDING_FIELDS)}

    def episode_worlds(self, brain, genomes, schedules, allow_place=True, allow_dig=True):
        return self._result(genomes, allow_place and allow_dig)

    def episode_worlds_pair(self, brain, genomes, knockout, schedules):
        return self._result(genomes), self._result(knockout)


_BUILDING_FIELDS = ("food", "alive_steps", "placed", "dam_standing", "water_retained", "building_verified")


def _ctx(agents=1, **options):
    args = RunOptions(seed=5, gens=1, eval_every=1, elites=1, mut_std=0.0, pop=4, seeds=4, steps=50, **options)
    ctx = SimpleNamespace(args=args, brain=None, evaluator=_Evaluator(), agents=agents, groups=4 // agents)
    ctx.eval_schedules, ctx.random_post = [], 0.0
    ctx.baselines = dict.fromkeys(("reactive_food", "wait_food", "fixed_post_food", "adaptive_post_food"), 1.0)
    return ctx


def test_stage2_fitness_weighs_early_food_and_survival():
    ctx = _ctx(agents=2, pre_weight=0.5, survival_weight=0.01)
    fitness, row = stage2.train_step(ctx, 3, {"tag": torch.arange(4)})
    pre = FOOD.mean(axis=0).reshape(-1)
    np.testing.assert_allclose(fitness, 10 * pre + 0.5 * pre + 0.01 * (100 + pre))
    assert row["alive_frac"] == pytest.approx((100 + pre).mean() / 50)
    schedules = ctx.evaluator.schedules
    assert [polarity for _seed, _key, polarity, _shift in schedules] == [0, 1, 0, 1]
    assert [seed for seed, *_ in schedules] == [17, 18, 19, 20]


@pytest.mark.parametrize("module", [stage3, building])
def test_solo_stage_fitness_adds_survival_and_turns_the_worlds(module):
    ctx = _ctx(survival_weight=0.01)
    fitness, _row = module.train_step(ctx, 3, {"tag": torch.arange(4)})
    food = SOLO_FOOD.mean(axis=0).reshape(-1)
    np.testing.assert_allclose(fitness, food + 0.01 * (100 + food))
    assert [(seed, side) for seed, side, _key in ctx.evaluator.schedules] == [(17, 0), (18, 1), (19, 2), (20, 3)]


def _evaluate(monkeypatch, module, ctx):
    monkeypatch.setattr(module, "learning_off", lambda genome: {"tag": 0 * genome["tag"]})
    return module.evaluate_best(ctx, 3, {"tag": torch.tensor(7.0)}, None)


def test_stage2_evaluation_keeps_both_phases_of_both_arms(monkeypatch):
    ctx = _ctx()
    ctx.evaluator.task = "stage2"
    outcome = _evaluate(monkeypatch, stage2, ctx)
    assert outcome.payload == (17.0, 17.5, 10.0, 10.5)
    assert outcome.key == (17.5,)
    names = ("eval_pre_plastic", "eval_post_plastic", "eval_pre_knockout", "eval_post_knockout")
    assert tuple(outcome.row_updates[name] for name in names) == outcome.payload


@pytest.mark.parametrize(("reactive_food", "no_dig_food"), [(1.0, 7.0), (17.0, None)])
def test_stage3_runs_the_no_dig_control_only_when_it_decides(monkeypatch, reactive_food, no_dig_food):
    ctx = _ctx()
    ctx.baselines["reactive_food"] = reactive_food
    outcome = _evaluate(monkeypatch, stage3, ctx)
    ev, ko, measured = outcome.payload
    assert (ev["food"], ko["food"], measured) == (17.0, 10.0, no_dig_food)
    assert outcome.row_updates["eval_food_no_dig"] == no_dig_food
    assert outcome.key == (no_dig_food is not None, 17.0)
    assert len(ctx.evaluator.calls) == (2 if no_dig_food is None else 3)


def test_building_evaluation_scores_three_arms(monkeypatch):
    ctx = _ctx()
    outcome = _evaluate(monkeypatch, building, ctx)
    assert ctx.evaluator.calls == [(7.0, False), (7.0, True), (0.0, True)]
    assert [arm["food"] for arm in outcome.payload] == [17.0, 7.0, 10.0]
    names = ("eval_food_plastic", "eval_food_no_place", "eval_food_knockout")
    assert [outcome.row_updates[name] for name in names] == [17.0, 7.0, 10.0]


@pytest.mark.parametrize("name", ["stage2", "stage3", "building"])
def test_setup_holds_out_balanced_worlds(monkeypatch, name):
    """Validation worlds stay apart from the training seeds, and their variants take turns."""
    module = {"stage2": stage2, "stage3": stage3, "building": building}[name]
    fake = lambda *args, **fields: SimpleNamespace(**fields)  # noqa: E731
    monkeypatch.setattr(module, "stage_context", fake)
    monkeypatch.setattr(module, "make_brain", lambda config: None)
    monkeypatch.setattr(
        module, {"stage2": "Stage2Evaluator", "stage3": "Stage3Evaluator"}.get(name, "BuildingEvaluator"), _Evaluator
    )
    monkeypatch.setattr(module, "_baselines", lambda *args: (0.0, 0.0, {}) if name == "stage2" else {})
    monkeypatch.setattr(stage2, "stage2_chems", lambda chem: (chem, chem))
    args = RunOptions(seed=5, gens=1, eval_every=1, elites=1, mut_std=0.0, eval_seeds=5, steps=100)
    ctx = module.setup(args, None, *((building.DAM,) if name == "building" else ()))
    schedules = ctx.eval_schedules
    assert [seed for seed, *_ in schedules] == [module.EVAL_SEED_BASE + i for i in range(5)]
    assert module.EVAL_SEED_BASE >= 10_000  # Training seeds wrap at 10,000.
    if name == "stage2":
        assert [polarity for _seed, _key, polarity, _shift in schedules] == [0, 1, 0, 1, 0]
        assert all(35 <= shift <= 65 for *_, shift in schedules)
    else:
        assert [side for _seed, side, _key in schedules] == [0, 1, 2, 3, 0]
