"""Check that liquids flow to a nearby drop and then rest (ADR 0035)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.physics.move import DROP_REACH, move_pass

pytestmark = pytest.mark.xdist_group("passes")

LENGTH = 24


@pytest.fixture(scope="module")
def flow(chem):
    """Return a function that fills boxes in a room, runs the move pass, and returns the material of each tick."""

    @jax.jit
    def ticks(cells):
        def tick(state, index):
            state = move_pass(state, chem, jax.random.fold_in(jax.random.PRNGKey(3), index), index % 8)
            return state, state.material

        return jax.lax.scan(tick, cells, jnp.arange(400))[1]

    def run(*boxes):
        cells = initial_cells(Config(LENGTH, 8, 8), chem)
        material = cells.material
        for name, box in boxes:
            material = material.at[box].set(chem.names.index(name))
        return np.concatenate([np.asarray(material)[None], np.asarray(ticks(cells.replace(material=material)))])

    return run


INSIDE = slice(1, -1)


@pytest.mark.parametrize("liquid", ["water", "oil"])
@pytest.mark.parametrize("depth", [1, 3])
def test_liquid_rests_on_level_ground(flow, liquid, depth):
    """A puddle on the floor and a part of a layer on a full pool never move."""
    pool = (liquid, np.s_[INSIDE, 1:depth, INSIDE])
    history = flow(pool, (liquid, np.s_[5:9, depth, 2:5]))
    np.testing.assert_array_equal(history, np.broadcast_to(history[0], history.shape))


@pytest.mark.parametrize("extra", [0, 1])
def test_liquid_finds_a_drop_only_within_reach(flow, chem, extra):
    """Water on a ledge in a one-cell channel flows off the end when the end is near enough."""
    start = 14 - DROP_REACH - extra
    history = flow(
        ("rock", np.s_[INSIDE, 1:5, INSIDE]),
        ("air", np.s_[INSIDE, 3, 3]),
        ("air", np.s_[14:-1, 1:3, 3]),
        ("water", np.s_[start, 3, 3]),
    )
    water = history == chem.names.index("water")
    assert water[-1, start, 3, 3] == bool(extra)
    assert water[-1, 14:, 1, 3].sum() == 1 - extra


def test_wall_of_water_levels_out(flow, chem):
    history = flow(("water", np.s_[1:9, 1:6, INSIDE])) == chem.names.index("water")
    heights = history[-1].sum(axis=1)[1:-1, 1:-1]
    assert heights.max() <= 3
    assert (heights > 0).mean() > 0.95
    np.testing.assert_array_equal(history[-64:], np.broadcast_to(history[-1], history[-64:].shape))


def test_water_spreads_under_oil(flow, chem):
    """The denser liquid finds its drop through the lighter one."""
    water = flow(("oil", np.s_[INSIDE, 1:5, INSIDE]), ("water", np.s_[1:9, 1:5, INSIDE]))[-1] == chem.names.index(
        "water"
    )
    assert not water[:, 4].any()
    assert water[14:, 1].any()
