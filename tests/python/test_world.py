"""Food-only world and mixed brains, on CPU with a tiny JaxLife world. Needs JaxLife (scripts/link_jaxlife.sh)."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.brains.actions import FOOD_ONLY_ACTIONS, mask_actions  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.food import RandomFood  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world, parse_shares  # noqa: E402


def _config(**food):
    return food_world_config(food=food or None, num_agents=16, map_size=16, seed=0)


def test_food_config_turns_off_extras() -> None:
    c = _config(FOOD_SPAWN_PER_STEP=5)
    assert c["NUM_BOTS"] == 0 and c["BOT_STEP_RATIO"] == 0 and c["HIT_STRENGTH"] == 0.0
    assert c["FOOD_SPAWN_PER_STEP"] == 5 and c["FOOD_AMOUNT"] == 32.0


def test_random_food_spawns_and_stays() -> None:
    c = _config(FOOD_INITIAL_CELLS=10, FOOD_SPAWN_PER_STEP=3, FOOD_AMOUNT=2.0, FOOD_MAX_PER_CELL=4.0)
    terrain, _, _ = RandomFood(c).initialize(jax.random.PRNGKey(0))
    energy = np.asarray(terrain.energy_amt)
    assert 0 < (energy > 0).sum() <= 10 and energy.max() <= 4.0
    assert np.all(np.asarray(terrain.energy_gain) == 0)

    class WS:  # the parts of WorldState that update reads
        def __init__(self, t):
            self.terrain = self.base_terrain = self.noise_angles = t

    new, _, _ = RandomFood(c).update(WS(terrain), jax.random.PRNGKey(1))
    added = np.asarray(new.energy_amt) - energy
    assert np.all(added >= 0) and 0 < added.sum() <= 3 * 2.0  # food only appears, never moves or decays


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


@pytest.fixture(scope="module")
def mixed_world():
    world = build_world(_config(), food=True, shares={"lstm": 0.5, "mlp": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def test_mixed_population_has_both_types(mixed_world) -> None:
    _, ws = mixed_world
    types = np.asarray(ws.agent_states.genome_params["type"])
    assert set(types.tolist()) == {0, 1}


def test_child_keeps_parent_type_and_masked_actions(mixed_world) -> None:
    world, ws = mixed_world
    parents = jax.tree.map(lambda x: x[:4], ws.agent_states)
    children = jax.vmap(world.agent.mutate)(jax.random.split(jax.random.PRNGKey(2), 4), parents)
    assert children.genome_params["type"].dtype == jnp.int32
    np.testing.assert_array_equal(children.genome_params["type"], parents.genome_params["type"])

    ws, _ = jax.jit(lambda s: jax.lax.scan(world.step, s, None, 3))(ws)
    last = np.asarray(ws.agent_states.last_action)[np.asarray(ws.agent_states.alive)]
    # Action.to_repr order: push=2, hit=4, message_other=6, terrain edits=7..10 are masked to zero.
    assert np.all(last[:, [2, 4, 6, 7, 8, 9, 10]] == 0)
    assert int(ws.t) == 3
