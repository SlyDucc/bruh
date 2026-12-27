"""Check the lifetime world rules: matched cues, gradual refills, the constant body, and the color schedule."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.tasks import lifetime
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, resolve_step
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents.senses import sense_all
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_stack, updated


class _Record(SimpleNamespace):
    """A namespace with the `replace` of the world records."""

    def replace(self, **changes):
        return _Record(**{**vars(self), **changes})


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def test_cues_never_age_or_emit(chem):
    ids = lifetime.cue_ids(chem)
    aged = chem.replace(max_age=chem.max_age + 5, emit_chance=chem.emit_chance + 0.5)
    for active in lifetime.chemistry(aged):
        assert not active.max_age[ids].any() and not active.emit_chance[ids].any()


def test_cues_have_the_same_thermal_properties_under_both_rules(chem):
    fruit, seed = lifetime.cue_ids(chem)
    for active in lifetime.chemistry(chem):
        for field in ("heat_capacity", "diffusivity", "burn_heat", "burn_ticks"):
            values = getattr(active, field)
            np.testing.assert_array_equal(values[fruit], values[seed], err_msg=field)
        assert active.energy[fruit] != active.energy[seed]
        assert active.toxicity[fruit] != active.toxicity[seed]


def test_the_two_colors_of_a_period_are_easy_to_tell_apart():
    colors = np.concatenate([lifetime.schedule(seed, 8, 4000)[2] for seed in range(20)]).astype(int)
    apart = (colors[:, 1] - colors[:, 0]) % 256
    assert apart.min() >= 80 and apart.max() < 176


def test_refills_are_balanced_and_skip_the_agents(chem):
    fruit, seed = (int(i) for i in lifetime.cue_ids(chem))
    pos = torch.tensor([[x, 3, z] for x in range(8) for z in range(8)])
    cells = _Record(material=torch.zeros((64, 5, 64), dtype=torch.uint8))
    bodies = SimpleNamespace(pos=pos)
    counts = np.zeros(2)
    for key in range(8):
        state = SimpleNamespace(cells=cells, bodies=bodies, key=rng.key(key))
        row = np.asarray(lifetime.replenish(torch.ones((64, 64), dtype=torch.bool), state, chem).material)[:, 3, :]
        assert not row[:8, :8].any()
        counts += [(row == fruit).sum(), (row == seed).sum()]
    assert 0.9 < counts.sum() / (8 * (64 * 64 - 64) / 32) < 1.1
    assert 0.4 < counts[0] / counts.sum() < 0.6


def test_eaters_wake_on_free_cells_that_differ(chem):
    air, soil = chem.names.index("air"), chem.names.index("soil")
    material = np.full((6, 5, 6), air, np.uint8)
    material[1:3, 3, 1:5] = soil
    pos = torch.tensor([[3, 3, 1], [3, 3, 2], [3, 3, 3], [3, 3, 4]])
    bodies = _Record(pos=pos, facing=torch.zeros(4, dtype=torch.int32))
    ate = torch.tensor([True, False, True, True])
    facings, places = set(), set()
    for key in range(20):
        state = SimpleNamespace(cells=_Record(material=torch.as_tensor(material)), bodies=bodies, key=rng.key(key))
        moved = lifetime.move_eaters(state, chem, ate)
        np.testing.assert_array_equal(moved.pos[1], pos[1])
        assert moved.facing[1] == 0
        eaters = [tuple(p) for p in np.asarray(moved.pos)[[0, 2, 3]].tolist()]
        # Column 4 holds the only free cells: soil fills columns 1 and 2, and the agents stand in column 3.
        assert len(set(eaters)) == 3 and {p[:2] for p in eaters} == {(4, 3)}
        places |= set(eaters)
        facings |= set(np.asarray(moved.facing)[[0, 2, 3]].tolist())
    assert len(places) == 4 and facings == {0, 1, 2, 3}


def test_eaters_stay_when_no_cell_is_free(chem):
    material = torch.full((4, 5, 4), chem.names.index("soil"), dtype=torch.uint8)
    bodies = _Record(pos=torch.tensor([[1, 3, 1]]), facing=torch.zeros(1, dtype=torch.int32))
    state = SimpleNamespace(cells=_Record(material=material), bodies=bodies, key=rng.key(0))
    np.testing.assert_array_equal(lifetime.move_eaters(state, chem, torch.ones(1, dtype=torch.bool)).pos, bodies.pos)


@pytest.mark.parametrize("choice", [2, 4, 5])  # Pick up, dig, push.
def test_only_a_meal_can_change_the_resting_world(chem, choice):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, _ = build_stage2_cells(cfg.grid, chem, 0, 1, per_cue=0)
    fruit = chem.names.index("fruit")
    cells = cells.replace(material=updated(cells.material, (5, 3, 4), fruit))
    pair, fixed = lifetime.meals_only(lifetime.chemistry(chem), cfg)
    for rules, config, moves in ((lifetime.chemistry(chem), cfg, True), (pair, fixed, False)):
        state = init_world(config, chem, _Still(), rng.key(0), torch.tensor([[4, 3, 4]], dtype=torch.int32), cells)
        for _ in range(int(chem.dig_steps[fruit]) + 1):
            state, *_ = resolve_step(state, updated(torch.zeros((1, 13)), (0, 7 + choice), 1.0), None, rules[0], config)
        assert (int(state.cells.material[5, 3, 4]) != fruit) == moves


class _Still:
    """A brain without memory for worlds that get their actions from the test."""

    def initialize_carry(self, key, obs=None):
        return torch.zeros(())


def test_each_world_sees_its_current_color_without_the_hidden_rule(chem):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 0, 1, per_cue=0)
    fruit = chem.names.index("fruit")
    cells = cells.replace(material=updated(cells.material, (5, 3, 4), fruit))
    state = init_world(cfg, chem, _Still(), rng.key(0), spawn, cells)
    worlds = tree_stack([state] * 2)
    starts = torch.tensor([[0, 2], [0, 4]])
    rules = torch.tensor([[True, False], [True, False]])
    colors = torch.tensor(np.stack([lifetime.schedule(seed, 2, 6)[2] for seed in (2, 8)]))
    pair = lifetime.chemistry(chem)
    step = torch.tensor([3, 3])
    active = lifetime.active_chemistry(pair, (starts, rules, colors), step)
    flipped = lifetime.active_chemistry(pair, (starts, ~rules, colors), step)
    assert active.energy[:, fruit].tolist() == [60, 0]
    assert flipped.energy[:, fruit].tolist() == [0, 60]
    readings = sense_all(worlds.cells, worlds.bodies, active, cfg.body)
    before_meal = sense_all(worlds.cells, worlds.bodies, flipped, cfg.body)
    for left, right in zip(readings, before_meal, strict=True):
        assert torch.equal(left, right)
    # Facing +x, near patch index 22 is the fruit one cell ahead.
    expected = torch.stack((colors[0, 1, 0], colors[1, 0, 0])).float() / 255.0
    torch.testing.assert_close(readings[0][:, 0, 22, :3], expected)

    bite = environment.Actions(torch.zeros(2, 1, 6), torch.ones(2, 1, dtype=torch.uint8), torch.zeros(2, 1, 1))
    for catalog, safe, toxic in ((active, 0, 1), (flipped, 1, 0)):
        after = environment.step(worlds, bite, catalog, cfg)
        assert after.bodies.energy[safe, 0] > worlds.bodies.energy[safe, 0]
        assert after.bodies.health[toxic, 0] < worlds.bodies.health[toxic, 0]


def test_a_meal_shows_only_in_the_reward(chem, monkeypatch):
    held = dict(
        health=torch.tensor([3.0, 9.0, 9.0]),
        energy=torch.tensor([50.0, 50.0, 50.0]),
        alive=torch.ones(3, dtype=torch.bool),
    )
    before = SimpleNamespace(**held)
    after = _Record(
        health=torch.tensor([-22.0, 9.5, 9.0]),
        energy=torch.tensor([49.0, 109.0, 49.0]),
        alive=torch.tensor([False, True, True]),
    )
    state = SimpleNamespace(
        step=torch.tensor(0, dtype=torch.int32), tick=torch.tensor(0, dtype=torch.int32), bodies=before
    )
    nxt = _Record(bodies=after, cells=None)
    food = torch.tensor([0.0, 60.0, 0.0])
    monkeypatch.setattr(lifetime, "advance_world", lambda *_, **__: (nxt, food, None, (None, after)))
    monkeypatch.setattr(lifetime, "replenish", lambda sites, state, chem: None)
    plan = (
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.bool),
        torch.zeros((1, 2, 3), dtype=torch.uint8),
    )
    final, choice = lifetime.transition(None, state, None, None, None, lifetime.chemistry(chem), plan)
    for name, value in held.items():
        np.testing.assert_array_equal(getattr(final.bodies, name), value)
    np.testing.assert_array_equal(choice, [-1, 1, 0])
    np.testing.assert_array_equal(final.last_reward_delta, [-25.0, 60.0, 0.0])


@pytest.mark.parametrize("ticks_per_step", [1, 2, 4, 8])
def test_every_step_gets_its_own_tick(chem, monkeypatch, ticks_per_step):
    def transition(sites, state, genomes, brain, cfg, pair, plan, rate_tick, meal_rest):
        return state, torch.tensor([rate_tick])

    monkeypatch.setattr(lifetime, "transition", transition)
    monkeypatch.setattr(lifetime, "food_sites", lambda cells, chem: None)
    run = lifetime.make_world_run(chem, None, SimpleNamespace(physics_ticks=ticks_per_step), 5)
    _final, ticks = run(SimpleNamespace(cells=None), None, None, None, None)
    np.testing.assert_array_equal(ticks[:, 0], np.arange(5) * ticks_per_step)
