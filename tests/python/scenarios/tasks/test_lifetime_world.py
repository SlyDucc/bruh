"""Check the lifetime world rules: matched cues, gradual refills, the constant body, and the color schedule."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, resolve_step
from evolutionary_neural_networks.scenarios.tasks import lifetime
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells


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
        assert not np.any(active.max_age[ids]) and not np.any(active.emit_chance[ids])


def test_cues_have_the_same_thermal_properties_under_both_rules(chem):
    fruit, seed = lifetime.cue_ids(chem)
    for active in lifetime.chemistry(chem):
        for field in ("heat_capacity", "conductivity", "diffusivity", "burn_heat", "burn_ticks"):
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
    pos = jnp.array([[x, 3, z] for x in range(8) for z in range(8)])
    cells = _Record(material=jnp.zeros((64, 5, 64), jnp.uint8))
    bodies = SimpleNamespace(pos=pos)
    counts = np.zeros(2)
    for key in range(8):
        state = SimpleNamespace(cells=cells, bodies=bodies, key=jax.random.PRNGKey(key))
        row = np.asarray(lifetime.replenish(jnp.ones((64, 64), bool), state, chem).material)[:, 3, :]
        assert not row[:8, :8].any()
        counts += [(row == fruit).sum(), (row == seed).sum()]
    assert 0.9 < counts.sum() / (8 * (64 * 64 - 64) / 32) < 1.1
    assert 0.4 < counts[0] / counts.sum() < 0.6


def test_eaters_wake_on_free_cells_that_differ(chem):
    air, soil = chem.names.index("air"), chem.names.index("soil")
    material = np.full((6, 5, 6), air, np.uint8)
    material[1:3, 3, 1:5] = soil
    pos = jnp.array([[3, 3, 1], [3, 3, 2], [3, 3, 3], [3, 3, 4]])
    bodies = _Record(pos=pos, facing=jnp.zeros(4, jnp.int32))
    ate = jnp.array([True, False, True, True])
    facings, places = set(), set()
    for key in range(20):
        state = SimpleNamespace(
            cells=_Record(material=jnp.asarray(material)), bodies=bodies, key=jax.random.PRNGKey(key)
        )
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
    material = jnp.full((4, 5, 4), chem.names.index("soil"), jnp.uint8)
    bodies = _Record(pos=jnp.array([[1, 3, 1]]), facing=jnp.zeros(1, jnp.int32))
    state = SimpleNamespace(cells=_Record(material=material), bodies=bodies, key=jax.random.PRNGKey(0))
    np.testing.assert_array_equal(lifetime.move_eaters(state, chem, jnp.ones(1, bool)).pos, bodies.pos)


@pytest.mark.parametrize("choice", [2, 4, 5])  # Pick up, dig, push.
def test_only_a_meal_can_change_the_resting_world(chem, choice):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    cells, _ = build_stage2_cells(cfg.grid, chem, 0, 1, per_cue=0)
    fruit = chem.names.index("fruit")
    cells = cells.replace(material=cells.material.at[5, 3, 4].set(fruit))
    pair, fixed = lifetime.meals_only(lifetime.chemistry(chem), cfg)
    for rules, config, moves in ((lifetime.chemistry(chem), cfg, True), (pair, fixed, False)):
        state = init_world(config, chem, _Still(), jax.random.PRNGKey(0), jnp.array([[4, 3, 4]]), cells)
        for _ in range(int(chem.dig_steps[fruit]) + 1):
            state, *_ = resolve_step(state, jnp.zeros((1, 13)).at[0, 7 + choice].set(1.0), None, rules[0], config)
        assert (int(state.cells.material[5, 3, 4]) != fruit) == moves


class _Still:
    """A brain without memory for worlds that get their actions from the test."""

    def initialize_carry(self, key, obs=None):
        return jnp.zeros(())


def test_a_meal_shows_only_in_the_reward(chem, monkeypatch):
    held = dict(health=jnp.array([3.0, 9.0, 9.0]), energy=jnp.array([50.0, 50.0, 50.0]), alive=jnp.ones(3, bool))
    before = SimpleNamespace(**held)
    after = _Record(
        health=jnp.array([-22.0, 9.5, 9.0]),
        energy=jnp.array([49.0, 109.0, 49.0]),
        alive=jnp.array([False, True, True]),
    )
    state = SimpleNamespace(step=jnp.int32(0), tick=jnp.int32(0), bodies=before)
    nxt = _Record(bodies=after, cells=None)
    food = jnp.array([0.0, 60.0, 0.0])
    monkeypatch.setattr(lifetime, "advance_world", lambda *_, **__: (nxt, food, None, (None, after)))
    monkeypatch.setattr(lifetime, "replenish", lambda sites, state, chem: None)
    plan = (jnp.zeros(1, jnp.int32), jnp.zeros(1, bool), jnp.zeros((1, 2, 3), jnp.uint8))
    final, choice = lifetime.transition(None, state, None, None, None, lifetime.chemistry(chem), plan)
    for name, value in held.items():
        np.testing.assert_array_equal(getattr(final.bodies, name), value)
    np.testing.assert_array_equal(choice, [-1, 1, 0])
    np.testing.assert_array_equal(final.last_reward_delta, [-25.0, 60.0, 0.0])


@pytest.mark.parametrize("residues", [(None,), (0, 4)])
def test_every_step_of_a_block_gets_its_own_tick(chem, monkeypatch, residues):
    def transition(sites, state, genomes, brain, cfg, pair, plan, rate_tick, residue, meal_rest):
        assert residue is None or residue in residues
        return state, jnp.atleast_1d(rate_tick)

    monkeypatch.setattr(lifetime, "transition", transition)
    monkeypatch.setattr(lifetime, "food_sites", lambda cells, chem: None)
    run = lifetime.make_world_run(chem, None, SimpleNamespace(physics_ticks=4), 5, residues)
    _final, ticks = run(_State(), None, None, None, None)
    np.testing.assert_array_equal(ticks[:, 0], np.arange(5) * 4)


@jax.tree_util.register_pytree_node_class
class _State:
    """An empty world state that a scan can carry."""

    cells = None

    def tree_flatten(self):
        return (), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls()
