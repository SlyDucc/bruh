"""World tests for lakes, water movement, action masks, and population shares."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from world_helpers import _State

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.brains.actions import FOOD_ONLY_ACTIONS, mask_actions  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.food import RandomFood  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world, parse_shares  # noqa: E402


def _water_config(**kw):
    return food_world_config(
        food={"FOOD_INITIAL_CELLS": 200, "WATER_BODIES": 3, "WATER_RADIUS": 3.0, **kw},
        num_agents=16, map_size=32, seed=0,
    )  # fmt: skip


def test_lakes_have_no_food_and_are_seen_in_move_cost() -> None:
    from evolutionary_neural_networks.world.config import WATER_MOVE_COST

    food = RandomFood(_water_config())
    terrain, base, _ = food.initialize(jax.random.PRNGKey(0))
    water = np.asarray(terrain.move_cost) >= WATER_MOVE_COST
    assert 0.03 < water.mean() < 0.4
    assert np.all(np.asarray(terrain.move_cost)[~water] == 1.0)
    assert not np.any(np.asarray(terrain.energy_amt)[water])
    ws = type("WS", (), {"terrain": terrain, "base_terrain": base, "noise_angles": terrain})
    new, _, _ = food.update(ws, jax.random.PRNGKey(1))
    np.testing.assert_array_equal(np.asarray(new.move_cost), np.asarray(terrain.move_cost))  # lakes stay
    assert not np.any(np.asarray(new.energy_amt)[water])


def test_an_old_snapshot_gets_lakes_when_it_is_prepared() -> None:
    old = RandomFood(_water_config(WATER_BODIES=0))
    terrain, base, _ = old.initialize(jax.random.PRNGKey(0))
    food = RandomFood(_water_config())
    ws = food.prepare(_State(terrain, base), jax.random.PRNGKey(2))
    again = food.prepare(ws, jax.random.PRNGKey(3))
    np.testing.assert_array_equal(np.asarray(again.terrain.move_cost), np.asarray(ws.terrain.move_cost))  # once
    new, _, _ = food.update(ws, jax.random.PRNGKey(1))
    water = np.asarray(RandomFood.water(new))
    assert water.any() and not np.any(np.asarray(new.energy_amt)[water])


def test_agents_start_on_land_and_never_step_onto_water() -> None:
    from evolutionary_neural_networks.world.setup import _is_water

    config = _water_config(WATER_BODIES=6, WATER_RADIUS=4.0)
    world = build_world(config, food=True, shares={"random": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))

    def wet(ws):
        a = ws.agent_states
        return np.asarray(_is_water(ws.terrain, a.pos_x, a.pos_y, config) & a.alive)

    a = ws.agent_states
    assert not np.asarray(_is_water(ws.terrain, a.pos_x, a.pos_y, config)).any()  # all 16 slots; 40% is water
    step = jax.jit(lambda ws: world.step(ws, None)[0])
    moved = 0.0
    for _ in range(150):
        nxt = step(ws)
        assert not wet(nxt).any()
        moved += float(np.abs(np.asarray(nxt.agent_states.pos_x - ws.agent_states.pos_x)).sum())
        ws = nxt
    assert moved > 0  # the random agents do move


def test_water_blocks_a_move_and_lets_the_agent_slide() -> None:
    """A wall of water at cell column x = 5: moves into it are cut to the part that stays on land."""
    from types import SimpleNamespace

    from evolutionary_neural_networks.world.config import WATER_MOVE_COST
    from evolutionary_neural_networks.world.setup import water_blocks_movement

    config = _water_config()
    world = build_world(config, food=True, shares={"random": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    move_cost = jnp.ones_like(ws.terrain.move_cost).at[5, :].set(WATER_MOVE_COST)
    ws = ws.replace(terrain=ws.terrain.replace(move_cost=move_cost))

    def moved(cell_x, dx, dy):
        def act(own_state, own_idx, world_state):
            a = jax.tree.map(jnp.zeros_like, world_state.agent_states)
            a = a.replace(pos_x=a.pos_x.at[own_idx].set(dx), pos_y=a.pos_y.at[own_idx].set(dy))
            return world_state.replace(agent_states=a), None, 0, None, 0, 0

        agent = SimpleNamespace(act=act)
        water_blocks_movement(agent, config)
        own = jax.tree.map(lambda x: x[0], ws.agent_states).replace(pos_x=cell_x * 8 + 4.0, pos_y=4 * 8 + 4.0)
        diff = agent.act(own, 0, ws)[0].agent_states
        return float(diff.pos_x[0]), float(diff.pos_y[0])

    assert moved(4, 8.0, 0.0) == (0.0, 0.0)  # straight into water: stays
    assert moved(4, 8.0, 8.0) == (0.0, 8.0)  # diagonal into water: slides along the shore
    assert moved(4, -8.0, 8.0) == (-8.0, 8.0)  # away from water: free
    assert moved(5, 8.0, 0.0) == (8.0, 0.0)  # on water (a new agent placed there): free, so it can get out


def test_mask_actions_keeps_only_allowed() -> None:
    from world.structs import Action

    a = Action(
        x_move=0.5, y_move=-0.5, push=1.0, eat=True, hit=1.0, reproduce=True, message_other=1.0,
        self_message=jnp.ones(3), other_message=jnp.ones(3), terrain_energy_gain=1.0, terrain_move_cost=1.0,
        terrain_push_cost=1.0, terrain_message_cost=1.0, terrain_reproduce_cost=1.0, read_terrain_bit=1.0,
    )  # fmt: skip
    m = mask_actions(a, FOOD_ONLY_ACTIONS)
    assert (m.x_move, m.y_move, bool(m.eat), bool(m.reproduce)) == (0.5, -0.5, True, True)
    assert float(m.hit) == 0.0 and float(m.push) == 0.0 and not np.any(np.asarray(m.other_message))
    with pytest.raises(ValueError):
        mask_actions(a, ("fly",))


def test_parse_shares() -> None:
    assert parse_shares("lstm=0.25,mlp=0.75") == {"lstm": 0.25, "mlp": 0.75}
    assert parse_shares("mlp") == {"mlp": 1.0}
    with pytest.raises(ValueError):
        parse_shares("transformer=1")
