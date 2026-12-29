"""Exercise food changes, feedback and deaths in the continuous Stage 2 world."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.scenarios.stage_common import with_plant_energy
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_leaves, tree_stack, updated


class Eat:
    """Try to eat on every step and remember the previous feedback."""

    def initialize_carry(self, key, obs=None):
        return dict(age=torch.zeros(()), previous=torch.zeros(()), td_cost=torch.zeros(()))

    def apply(self, params, carry, obs):
        action = BrainAction(logits=updated(torch.zeros(13), 8, 1.0))
        return action, {**carry, "age": carry["age"] + 1, "previous": obs.reward_delta}


@pytest.fixture
def world():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 14, 1, per_cue=0)
    state = init_world(cfg, chem, Eat(), rng.key(0), spawn, cells)
    return chem, cfg, state.replace(bodies=state.bodies.replace(energy=torch.tensor([5.0])))


def _fruit(state, chem):
    cells = state.cells
    return state.replace(cells=cells.replace(material=updated(cells.material, (5, 3, 4), chem.names.index("fruit"))))


def test_only_seed_and_fruit_exchange_values_and_the_senses_do_not_reveal_them(world):
    chem, cfg, state = world
    ids = adaptation.food_ids(chem)
    plan = adaptation.schedule(chem, 31000, 31, 3)
    assert torch.equal(plan, adaptation.schedule(chem, 31000, 31, 3))
    assert plan.shape == (11, len(chem.names))
    assert plan[:, ids].tolist() == [[40, -1, 60], [60, -1, 40]] * 5 + [[40, -1, 60]]
    other = adaptation.schedule(chem, 31002, 31, 3)
    assert torch.equal(plan[1:], other[:-1])
    assert torch.equal(plan[0], with_plant_energy(chem, -1).energy)
    assert chem.energy[ids].tolist() == [40, 20, 60]
    active = adaptation.active_chemistry(chem, plan, torch.tensor(3), 3)
    assert active.toxicity is chem.toxicity and active.color is chem.color
    state = _fruit(state, chem)
    original, changed = (tree_leaves(observe_world(state, c, cfg)) for c in (chem, active))
    for before, after in zip(original, changed, strict=True):
        assert torch.equal(before, after)
    assert torch.equal(adaptation.active_chemistry(chem, plan, torch.tensor(35), 3).energy, plan[-1])


def test_same_food_on_consecutive_steps_pays_the_new_value_without_resetting_the_body_or_brain(world):
    chem, cfg, state = world
    plan = adaptation.schedule(chem, 31000, 4, 1)
    for t, value in enumerate((60, 40)):
        before = _fruit(state, chem)
        state, metrics = adaptation.transition(before, torch.zeros(1), chem, Eat(), cfg, plan=plan, interval=1)
        assert int(state.step) == t + 1 and state.brain_carry["age"] == t + 1
        assert torch.equal(state.brain_carry["previous"], before.last_reward_delta)
        assert torch.equal(state.bodies.pos, before.bodies.pos)
        assert state.cells.material[5, 3, 4] != chem.names.index("fruit")
        assert metrics["food_eaten"] == value
        delta = state.bodies.energy - before.bodies.energy
        assert value - 1 < delta < value
        assert torch.equal(state.last_reward_delta, delta)
        assert state.brain_carry["td_cost"] == 0


def test_different_worlds_change_at_their_own_step_and_credit_only_available_capacity(world):
    chem, cfg, state = world
    state = _fruit(state, chem)
    capped = state.replace(bodies=state.bodies.replace(energy=torch.tensor([cfg.body.max_energy - 1.0])))
    states = tree_stack([capped, state.replace(step=state.step + 1), state.replace(step=state.step + 1)])
    plans = torch.stack([adaptation.schedule(chem, s, 4, 1) for s in (31000, 31000, 31002)])
    nxt, row = adaptation.transition(states, torch.zeros(3, 1), chem, Eat(), cfg, plan=plans, interval=1)
    assert row["food_eaten"].flatten().tolist() == [60, 40, 60]
    assert nxt.bodies.energy[0] == cfg.body.max_energy and nxt.last_reward_delta[0] == 1
    assert torch.equal(row["food_energy_gain"], nxt.last_reward_delta)


@pytest.mark.parametrize("step", [None, 0, 1, 2], ids=["stage1", "before", "after", "second-change"])
def test_eating_a_plant_costs_one_extra_energy_and_gives_no_food_credit(world, step):
    chem, cfg, state = world
    plant = chem.names.index("plant")
    cell = (5, 3, 4)
    state = state.replace(step=state.step + (step or 0))
    planted = state.replace(cells=state.cells.replace(material=updated(state.cells.material, cell, plant)))
    plan = adaptation.schedule(chem, 31000, 4, 1)

    def act(s):
        if step is None:
            return step_world(s, torch.zeros(1), with_plant_energy(chem, -1), Eat(), cfg)
        return adaptation.transition(s, torch.zeros(1), chem, Eat(), cfg, plan=plan, interval=1)

    empty, _ = act(state)
    eaten, row = act(planted)
    assert eaten.cells.material[cell] != plant and chem.energy[plant] == 20
    torch.testing.assert_close(eaten.bodies.energy, empty.bodies.energy - 1)
    assert torch.equal(eaten.bodies.health, empty.bodies.health)
    assert row["food_eaten"].item() == row["food_energy_gain"].item() == 0
    assert eaten.last_reward_delta.item() < 0
    if step is not None:
        assert torch.equal(eaten.last_reward_delta, eaten.bodies.energy - planted.bodies.energy)


def test_terminal_cost_counts_and_an_empty_world_stops_without_credit_for_unplayed_steps(world, monkeypatch):
    chem, cfg, state = world
    state = state.replace(bodies=state.bodies.replace(energy=torch.tensor([0.1]), health=torch.ones(1)))
    plan = adaptation.schedule(chem, 0, 8, 4)
    dead, _ = adaptation.transition(state, torch.zeros(1), chem, Eat(), cfg, plan=plan, interval=4)
    assert not dead.bodies.alive.any() and dead.last_reward_delta.item() == pytest.approx(-0.1)
    later, _ = adaptation.transition(dead, torch.zeros(1), chem, Eat(), cfg, plan=plan, interval=4)
    assert not later.bodies.alive.any() and later.last_reward_delta.item() == 0
    monkeypatch.setattr(adaptation, "CHUNK_STEPS", 2)
    calls = []
    run = adaptation.run_steps

    def record(*args, **kwargs):
        calls.append(args[5])
        return run(*args, **kwargs)

    monkeypatch.setattr(adaptation, "run_steps", record)
    metrics = adaptation.rollout(state, torch.zeros(1), plan, chem=chem, brain=Eat(), config=cfg, steps=8, interval=4)
    assert calls == [2]
    assert [x.item() for x in metrics] == pytest.approx([0, 0, 0, 0, 0, 0, -0.1])
