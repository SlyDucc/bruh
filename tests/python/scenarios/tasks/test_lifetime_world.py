"""Check the lifetime world rules: matched cues, gradual refills, the constant body, and the color schedule."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.scenarios.tasks import lifetime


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
    acted = SimpleNamespace(food_eaten=jnp.array([0.0, 60.0, 0.0]), health=after.health)
    monkeypatch.setattr(lifetime, "advance_world", lambda *_, **__: (nxt, None, acted))
    monkeypatch.setattr(lifetime, "replenish", lambda sites, state, chem: None)
    plan = (jnp.zeros(1, jnp.int32), jnp.zeros(1, bool), jnp.zeros((1, 2, 3), jnp.uint8))
    final, choice = lifetime.transition(None, state, None, None, None, lifetime.chemistry(chem), plan)
    for name, value in held.items():
        np.testing.assert_array_equal(getattr(final.bodies, name), value)
    np.testing.assert_array_equal(choice, [-1, 1, 0])
    np.testing.assert_array_equal(final.last_reward_delta, [-25.0, 60.0, 0.0])


@pytest.mark.parametrize("residues", [(None,), (0, 4)])
def test_every_step_of_a_block_gets_its_own_tick(chem, monkeypatch, residues):
    def transition(sites, state, genomes, brain, cfg, pair, plan, rate_tick, residue):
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
