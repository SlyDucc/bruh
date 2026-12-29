"""Check that a replayed world starts from the same state, settings and food rules as the training world it shows."""

from argparse import Namespace
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._pytree import keystr, tree_flatten_with_path

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.scenarios import stage_common
from evolutionary_neural_networks.scenarios.environments import EnvironmentMix
from evolutionary_neural_networks.scenarios.evaluation import building
from evolutionary_neural_networks.scenarios.evaluation.comm import CommEvaluator
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator
from evolutionary_neural_networks.scenarios.evaluation.stage2 import Stage2Evaluator
from evolutionary_neural_networks.scenarios.evaluation.stage3 import Stage3Evaluator
from evolutionary_neural_networks.scenarios.evolution.placement import slot_order
from evolutionary_neural_networks.scenarios.scripted.comm import ScriptedScout
from evolutionary_neural_networks.scenarios.stages import STAGES
from evolutionary_neural_networks.scenarios.tasks import adaptation, comm, lifetime, stage2
from evolutionary_neural_networks.scenarios.world import WorldState
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import tree_leaves
from evolutionary_neural_networks.viewer import replay, runs

ROOT = Path(__file__).resolve().parents[3] / "tests/fixtures/runs"
SEED, SEEDS, GEN, INDEX = 5, 3, 1, 1
OPTIONS = {
    "stage1": dict(
        pop=8, agents_per_world=4, grid=[16, 10, 16], environment="patchwork", region_side=8, spawn="cluster"
    ),
    "stage3": dict(pop=3, agents_per_world=1),
    "stage2": dict(pop=8, agents_per_world=4, grid=[12, 8, 12], eat_cost=0.7),
    "stage4": dict(pop=3, agents_per_world=1, bricks=3, breach_width=1),
    "stage4_stepup": dict(pop=3, agents_per_world=1, bricks=5, ledge_height=2),
}


def _replay(stage, options, source="stage1-face-51acaae"):
    item = runs.discover([ROOT])[str(ROOT / source)]
    item = dict(item, stage=stage, options=options, seed=SEED, seeds=SEEDS, generation=GEN, fluid=True)
    return replay.Replay(item, GEN, INDEX)


def _assert_same(tree, batch, world):
    """Check a world state against one world of a training batch."""
    left, right = tree_flatten_with_path(tree)[0], tree_leaves(batch)
    assert len(left) == len(right)
    for (path, value), many in zip(left, right, strict=True):
        assert torch.equal(value, many[world]), keystr(path)


def _assert_equal(left, right):
    for one, other in zip(tree_leaves(left), tree_leaves(right), strict=True):
        torch.testing.assert_close(one, other, rtol=0, atol=0)


def _training_schedule():
    return stage_common.train_world_seeds(SEED, GEN, SEEDS, 10_000), stage_common.train_keys(SEED, GEN, SEEDS)


def test_stage1_replay_starts_like_training(chem):
    options = OPTIONS["stage1"]
    sim = _replay("stage1", options)
    worlds = EnvironmentMix.from_options("patchwork", options["region_side"], "")
    evaluator = ForagingEvaluator(chem, sim._world_cfg, sim.limit, worlds, options["spawn"])
    states = evaluator._seed_worlds(list(zip(*_training_schedule(), strict=True)), sim._brain, groups=2)
    _assert_same(sim.initial, states, INDEX * 2)


@pytest.mark.parametrize(
    "mode, placement_seed, groups",
    [
        ({"selection": "memory"}, SEED, 2),
        ({"paired_gate": True}, SEED, 2),
        ({"finalists": 4, "finalist_seeds": 1}, SEED, 2),
        ({"finalists": 4, "finalist_seeds": 2}, SEED + 101, 1),
    ],
    ids=["memory", "paired", "screening", "finalists"],
)
def test_stage1_replay_preserves_shuffled_spawns(chem, mode, placement_seed, groups):
    extra = mode.get("finalist_seeds", 0)
    options = dict(OPTIONS["stage1"], seed=SEED, seeds=SEEDS - extra, **mode)
    sim = _replay("stage1", options)
    worlds = EnvironmentMix.from_options("patchwork", options["region_side"], "")
    evaluator = ForagingEvaluator(chem, sim._world_cfg, sim.limit, worlds, options["spawn"])
    seed, key = stage_common.train_worlds(SEED, GEN, options["seeds"], extra, 10_000)[INDEX]
    order = slot_order(placement_seed, GEN, seed, options["agents_per_world"])
    states = evaluator._seed_worlds([(seed, key)], sim._brain, groups, slot_orders=[order])
    _assert_same(sim.initial, states, 0)


def test_stage3_replay_starts_like_training(chem):
    sim = _replay("stage3", OPTIONS["stage3"])
    seeds, keys = _training_schedule()
    schedules = [(seeds[i], i % 4, keys[i]) for i in range(SEEDS)]
    evaluator = Stage3Evaluator(chem, sim._world_cfg, sim.limit)
    states, *_ = evaluator._seed_worlds(schedules, sim._brain, groups=OPTIONS["stage3"]["pop"])
    _assert_same(sim.initial, states, INDEX * OPTIONS["stage3"]["pop"])


def test_stage1_checkpoint_replay_keeps_a_fixed_food_table_and_preserves_older_runs(chem):
    options = dict(OPTIONS["stage1"], plant_energy=-1, steps=8)
    old = _replay("stage1", OPTIONS["stage1"])
    sim = _replay("stage1", options)
    ids = adaptation.food_ids(chem)
    assert old._chem.energy[ids].tolist() == [40, 20, 60]
    assert sim._chem.energy[ids].tolist() == [40, -1, 60]
    active = stage_common.with_plant_energy(chem, -1)
    expected = sim.initial
    sim.reset_state()
    for _ in range(sim.limit):
        expected, _ = replay.step_world(expected, sim._genomes, active, sim._brain, sim._world_cfg)
        sim.step_once()
        _assert_equal(sim._state, expected)
        assert sim.foraging.active(sim._state.step).energy[ids].tolist() == [40, -1, 60]


def test_stage2_ecosystem_replay_keeps_the_training_world_and_schedule(chem):
    options = dict(OPTIONS["stage2"], curriculum="ecosystem", steps=24, food_interval=6, extra_food_density=0.05)
    sim = _replay("stage2", options)
    seeds, keys = _training_schedule()
    mix = EnvironmentMix.from_options("ecosystem", extra_food_density=0.05)
    evaluator = ForagingEvaluator(chem, sim._world_cfg, sim.limit, mix)
    states = evaluator._seed_worlds(list(zip(seeds, keys, strict=True)), sim._brain, groups=2)
    _assert_same(sim.initial, states, INDEX * 2)
    plan = adaptation.schedule(chem, seeds[INDEX], sim.limit, 6)
    expected = sim.initial
    sim.reset_state()
    for t in range(sim.limit):
        assert torch.equal(sim.foraging.active(sim._state.step).energy, plan[t // 6])
        expected, row = adaptation.transition(
            expected, sim._genomes, chem, sim._brain, sim._world_cfg, plan=plan, interval=6
        )
        sim.step_once()
        _assert_equal(sim._state, expected)
        assert torch.equal(sim.foraging.delta, row["reward_delta"])
    sim.reset_state()
    _assert_equal(sim._state, sim.initial)
    assert not sim.foraging.meals.any()


def test_stage2_replay_starts_and_shifts_like_training(monkeypatch, chem):
    options = OPTIONS["stage2"]
    sim = _replay("stage2", options)
    args = Namespace(**options, physics_ticks=4, fluid_flow=True)
    assert sim._world_cfg == stage_common.world_config(args)
    chem_a, chem_b = stage2.stage2_chems(chem)
    seeds, keys = _training_schedule()
    evaluator = Stage2Evaluator(chem_a, chem_b, sim._world_cfg, sim.limit)
    schedules = [(seeds[i], keys[i], i % 2, 0) for i in range(SEEDS)]
    states, *_ = evaluator._seed_worlds(schedules, sim._brain, groups=2)
    _assert_same(sim.initial, states, INDEX * 2)

    monkeypatch.setattr(replay, "step_world", lambda state, genomes, active, *args, **kwargs: active.energy)
    shift = stage2.draw_shift_schedule(seeds[INDEX], sim.limit, INDEX % 2)[1]
    # World 1 starts with the second food rule and changes to the first one at the shift.
    for step, rule in ((shift - 1, chem_b), (shift, chem_a)):
        energy = sim._step_fn(sim.initial.replace(step=torch.tensor(step, dtype=torch.int32)), None)
        assert torch.equal(energy, rule.energy)


class _Busy:
    """Any brain, but its agent walks, and the view decides whether it turns and whether it bites, picks up or digs."""

    def __init__(self, brain):
        self.brain = brain

    def __getattr__(self, name):
        return getattr(self.brain, name)

    def apply(self, genome, carry, obs):
        action, carry = self.brain.apply(genome, carry, obs)
        view = (torch.sum(obs.spatial) * 7) % 1
        act = torch.where(view < 1 / 3, 8, torch.where(view < 2 / 3, 9, 11))
        indices = torch.arange(action.logits.shape[-1])
        logits = torch.where(indices == 0, view * 5 % 1, ((indices == 1) | (indices == act)).float())
        return action.replace(logits=logits), carry


@pytest.mark.parametrize("saved, meal_rest", [({}, 0), ({"meal_rest": 3}, 3)])
def test_lifetime_replay_plays_like_training(monkeypatch, chem, saved, meal_rest):
    make_brain = replay.make_brain
    monkeypatch.setattr(replay, "make_brain", lambda *args, **kwargs: _Busy(make_brain(*args, **kwargs)))
    steps, periods = 24, 2
    options = dict(OPTIONS["stage2"], curriculum="lifetime", steps=steps, color_periods=periods, **saved)
    sim = _replay("stage2", options)
    run = lifetime.make_world_run(chem, sim._brain, sim._world_cfg, steps, meal_rest=meal_rest)
    plan = map(torch.as_tensor, lifetime.schedule(_training_schedule()[0][INDEX], periods, steps))
    initial = WorldState(**{field.name: getattr(sim.initial, field.name) for field in fields(WorldState)})
    expected, choices = run(initial, sim._genomes, *plan)
    assert choices.any()
    sim.reset_state()
    for _ in range(steps):
        sim.step_once()
    _assert_equal(sim._state, expected)


@pytest.mark.parametrize("index, groups", [(0, 4), (2, 2)])
def test_finalist_worlds_replay_like_training(chem, index, groups):
    options = dict(OPTIONS["stage2"], pop=16, seeds=1, finalists=8, finalist_seeds=2)
    item = runs.discover([ROOT])[str(ROOT / "stage1-face-51acaae")]
    item = dict(item, stage="stage2", options=options, seed=SEED, seeds=3, generation=GEN, fluid=True)
    sim = replay.Replay(item, GEN, index)
    seeds, keys = zip(*stage_common.train_worlds(SEED, GEN, 1, 2, 10_000), strict=True)
    evaluator = Stage2Evaluator(*stage2.stage2_chems(chem), sim._world_cfg, sim.limit)
    states, *_ = evaluator._seed_worlds([(seeds[index], keys[index], 0, 0)], sim._brain, groups=groups)
    _assert_same(sim.initial, states, 0)


@pytest.mark.parametrize("stage, task", [("stage4", building.DAM), ("stage4_stepup", building.STEP_UP)])
def test_building_replay_starts_like_training(chem, stage, task):
    options = OPTIONS[stage]
    sim = _replay(stage, options)
    grid = STAGES[stage].defaults["grid"]
    args = Namespace(**options, grid=grid, steps=sim.limit, inventory_size=4, physics_ticks=4, fluid_flow=True)
    evaluator = building.BuildingEvaluator(task, chem, args)
    assert sim._world_cfg == evaluator._configs[True]
    seeds, keys = _training_schedule()
    schedules = [(seeds[i], i % 4, keys[i]) for i in range(SEEDS)]
    states, *_ = evaluator._batch(schedules, sim._brain, options["pop"], True)
    _assert_same(sim.initial, states, INDEX * options["pop"])
    assert sim._chem.names == evaluator._roll_chem.names
    for field in fields(sim._chem):
        if field.name != "names":
            _assert_equal(getattr(sim._chem, field.name), getattr(evaluator._roll_chem, field.name))


def test_comm_replay_starts_like_training(monkeypatch, chem):
    pop, seen = 3, {}

    def trial(state, scout, listener, west, east, food, key, ctx):
        seen["replay"] = (state, west, east, food, key)
        return None, lambda carry, step: (carry, step), 12

    def rollout(*args, rng_keys=None, **kwargs):
        def run(states, scouts, listeners, west, east, food, keys=rng_keys):
            seen["training"] = (states, west, east, food, keys)
            worlds = len(keys)
            return [np.zeros((worlds, 1))] * 9

        return run

    monkeypatch.setattr(comm, "prepare_trial_scan", trial)
    monkeypatch.setattr(comm, "make_comm_rollout", rollout)
    monkeypatch.setattr(comm, "signal_mutual_info_bits", lambda *_: 0.0)
    sim = _replay("comm", dict(pop=pop, mode="listener", steps=6, trials=2), "comm-c1a-listener")
    seeds, keys = _training_schedule()
    schedules = [(seeds[i], i % 4, (i + GEN) % 2, keys[i]) for i in range(SEEDS)]
    evaluator = CommEvaluator(chem, Config(16, 10, 16), 6, 2, 1, fluid_flow=True)
    assert isinstance(sim._brain, GrowingBrain) and sim._world_cfg == evaluator._cfg()
    evaluator.episode(schedules, pop, sim._brain, sim._brain, None, ScriptedScout(), None)
    _assert_same(seen["replay"], seen["training"], INDEX * pop)
