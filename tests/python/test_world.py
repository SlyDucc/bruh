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
    assert _config()["FOOD_SPAWN_PER_STEP"] == 4  # with FOOD_DECAY (see FOOD_DEFAULTS)


def test_random_food_spawns_and_stays() -> None:
    c = _config(
        FOOD_INITIAL_CELLS=10,
        FOOD_SPAWN_PER_STEP=3,
        FOOD_AMOUNT=2.0,
        FOOD_MAX_PER_CELL=4.0,
        FOOD_DECAY=0.0,
        FOOD_PATCHES=0,
    )
    terrain, _, _ = RandomFood(c).initialize(jax.random.PRNGKey(0))
    energy = np.asarray(terrain.energy_amt)
    assert 0 < (energy > 0).sum() <= 10 and energy.max() <= 4.0
    assert np.all(np.asarray(terrain.energy_gain) == 0)

    class WS:  # the parts of WorldState that update reads
        def __init__(self, t):
            self.terrain = self.base_terrain = self.noise_angles = t

    new, _, _ = RandomFood(c).update(WS(terrain), jax.random.PRNGKey(1))
    added = np.asarray(new.energy_amt) - energy
    assert np.all(added >= 0) and 0 < added.sum() <= 3 * 2.0  # with FOOD_DECAY 0, food only appears


class _WS:  # the parts of WorldState that RandomFood.update reads
    def __init__(self, t):
        self.terrain = self.base_terrain = self.noise_angles = t


def test_random_food_decays() -> None:
    assert _config()["FOOD_DECAY"] == 0.001  # on by default (see FOOD_DEFAULTS)
    c = _config(FOOD_INITIAL_CELLS=10, FOOD_SPAWN_PER_STEP=0, FOOD_DECAY=0.1)
    terrain, _, _ = RandomFood(c).initialize(jax.random.PRNGKey(0))
    new, _, _ = RandomFood(c).update(_WS(terrain), jax.random.PRNGKey(1))
    np.testing.assert_allclose(np.asarray(new.energy_amt), 0.9 * np.asarray(terrain.energy_amt), rtol=1e-6)


def test_random_food_decay_bounds_the_total() -> None:
    """With no eating, the food on the map goes to about spawn x amount / decay and stays there."""
    c = _config(FOOD_INITIAL_CELLS=0, FOOD_SPAWN_PER_STEP=2, FOOD_AMOUNT=1.0, FOOD_MAX_PER_CELL=1e6, FOOD_DECAY=0.05)
    food = RandomFood(c)
    terrain, _, _ = food.initialize(jax.random.PRNGKey(0))

    def body(t, rng):
        t, _, _ = food.update(_WS(t), rng)
        return t, t.energy_amt.sum()

    _, totals = jax.lax.scan(body, terrain, jax.random.split(jax.random.PRNGKey(1), 400))
    assert float(totals[-1]) == pytest.approx(2 * 1.0 / 0.05, rel=0.01)  # 40; the decay is 0.95^400 from done


def test_random_food_without_decay_key_keeps_old_behavior() -> None:
    """A config saved before FOOD_DECAY existed (an old snapshot) gets no decay, not the new default."""
    c = _config(FOOD_SPAWN_PER_STEP=0)
    del c["FOOD_DECAY"]
    terrain, _, _ = RandomFood(c).initialize(jax.random.PRNGKey(0))
    new, _, _ = RandomFood(c).update(_WS(terrain), jax.random.PRNGKey(1))
    np.testing.assert_array_equal(np.asarray(new.energy_amt), np.asarray(terrain.energy_amt))


def _patch_food(**kw):
    settings = {"MAP_SIZE": 32, "FOOD_INITIAL_CELLS": 40, "FOOD_SPAWN_PER_STEP": 4, "FOOD_AMOUNT": 1.0,
                "FOOD_MAX_PER_CELL": 1e6, "FOOD_DECAY": 0.0, "FOOD_PATCHES": 2, "FOOD_PATCH_RADIUS": 1.0}  # fmt: skip
    return RandomFood(_config(**{**settings, **kw}))


def _ring_distance(cells, centers, size):
    d = np.abs(cells[:, None, :] - centers[None, :, :])
    d = np.minimum(d, size - d)
    return d.max(axis=2).min(axis=1)  # to the nearest center, in the larger axis


def test_patch_food_lands_near_the_centers() -> None:
    food = _patch_food()
    terrain, base, _ = food.initialize(jax.random.PRNGKey(0))
    centers = np.asarray(food.centers(base))
    assert centers.shape == (2, 2)
    cells = np.argwhere(np.asarray(terrain.energy_amt) > 0)
    assert len(cells) > 0 and _ring_distance(cells, centers, 32).max() <= 6  # 6 standard deviations
    ws = type("WS", (), {"terrain": terrain, "base_terrain": base, "noise_angles": terrain})
    new, new_base, _ = food.update(ws, jax.random.PRNGKey(1))
    np.testing.assert_array_equal(np.asarray(food.centers(new_base)), centers)  # no moving by default
    assert float(new.energy_amt.sum()) == pytest.approx(float(terrain.energy_amt.sum()) + 4.0)


def test_patches_move_about_every_T_steps() -> None:
    food = _patch_food(FOOD_PATCH_MOVE_EVERY=20.0)
    terrain, base, _ = food.initialize(jax.random.PRNGKey(0))

    def body(state, rng):
        t, b = state
        ws = type("WS", (), {"terrain": t, "base_terrain": b, "noise_angles": t})
        t2, b2, _ = food.update(ws, rng)
        moved = jnp.any(food.centers(b2) != food.centers(b), axis=1)
        return (t2, b2), moved

    _, moved = jax.lax.scan(body, (terrain, base), jax.random.split(jax.random.PRNGKey(1), 2000))
    rate = float(np.asarray(moved).mean())
    assert 0.03 < rate < 0.07  # 1/20, minus the rare jumps to the same cell


class _State:
    """The parts of WorldState that RandomFood.prepare and update use, with replace()."""

    def __init__(self, terrain, base_terrain, noise_angles=None):
        self.terrain, self.base_terrain = terrain, base_terrain
        self.noise_angles = terrain if noise_angles is None else noise_angles

    def replace(self, **kw):
        return _State(**{"terrain": self.terrain, "base_terrain": self.base_terrain, **kw})


def test_an_old_snapshot_gets_patch_centers_when_it_is_prepared() -> None:
    """A base terrain without centers (a world that had no patches) gets centers, and food lands near them."""
    old = RandomFood(_config(MAP_SIZE=32, FOOD_INITIAL_CELLS=0, FOOD_DECAY=0.0))
    terrain, base, _ = old.initialize(jax.random.PRNGKey(0))
    food = _patch_food(FOOD_SPAWN_PER_STEP=50)
    ws = food.prepare(_State(terrain, base), jax.random.PRNGKey(2))
    new, new_base, _ = food.update(ws, jax.random.PRNGKey(1))
    assert float(new_base.bits[1, 0]) == 1.0
    cells = np.argwhere(np.asarray(new.energy_amt) > 0)
    assert _ring_distance(cells, np.asarray(food.centers(new_base)), 32).max() <= 6
    assert float(np.abs(np.asarray(new.bits)).sum()) == 0.0  # the visible terrain keeps its bits


def _center_distances(food, centers):
    d = np.abs(centers[:, None, :] - centers[None, :, :])
    d = np.minimum(d, food.size - d)
    return np.sqrt((d**2).sum(-1)) + np.eye(len(centers)) * 1e9


def test_new_worlds_have_moving_patches_and_old_configs_do_not() -> None:
    c = food_world_config(num_agents=16, map_size=64)
    food = RandomFood(c)
    assert food.patches == 8 and food.move_every == 500.0 and food.min_distance == 12.0
    old = {k: v for k, v in c.items() if not k.startswith("FOOD_PATCH")}
    assert RandomFood(old).patches == 0  # a snapshot from before patches keeps random cells
    no_min = {k: v for k, v in c.items() if k != "FOOD_PATCH_MIN_DISTANCE"}
    assert RandomFood(no_min).min_distance == 0.0  # and one from before the minimum distance keeps none


def test_patch_centers_keep_the_minimum_distance() -> None:
    c = food_world_config(food={"FOOD_PATCH_MOVE_EVERY": 5.0}, num_agents=16, map_size=64)
    food = RandomFood(c)
    terrain, base, _ = food.initialize(jax.random.PRNGKey(0))
    assert _center_distances(food, np.asarray(food.centers(base))).min() >= 12.0

    def body(state, rng):
        t, b = state
        ws = type("WS", (), {"terrain": t, "base_terrain": b, "noise_angles": t})
        t2, b2, _ = food.update(ws, rng)
        return (t2, b2), food.centers(b2)

    _, centers = jax.lax.scan(body, (terrain, base), jax.random.split(jax.random.PRNGKey(1), 400))
    centers = np.asarray(centers)
    assert min(_center_distances(food, c).min() for c in centers) >= 12.0
    assert (centers[1:] != centers[:-1]).any(axis=2).mean() > 0.1  # the centers do move (1 in 5 steps)


def test_a_map_too_small_for_the_distance_spreads_the_centers_out() -> None:
    food = _patch_food(MAP_SIZE=16, FOOD_PATCHES=6, FOOD_PATCH_MIN_DISTANCE=50.0)
    _, base, _ = food.initialize(jax.random.PRNGKey(0))
    assert _center_distances(food, np.asarray(food.centers(base))).min() >= 3.0  # far apart, not 50


def test_patch_food_checks_its_settings() -> None:
    with pytest.raises(ValueError, match="FOOD_PATCHES"):
        _patch_food(FOOD_PATCHES=17)
    with pytest.raises(ValueError, match="RADIUS"):
        RandomFood(_config(FOOD_PATCHES=2, FOOD_PATCH_RADIUS=0.0))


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


@pytest.mark.parametrize(
    ("shares", "only_reset", "min_agents_zero"),
    [
        ({"mlp": 0.5, "lstm": 0.5}, True, False),
        ({"mlp": 0.5, "lstm": 0.5}, False, False),
        ({"still": 1.0}, True, False),
        ({"still": 1.0}, False, False),
        ({"mlp": 0.5, "lstm": 0.5}, True, True),  # the benchmark arena's setting
    ],
)
def test_lazy_random_agents_match_jaxlife(shares, only_reset, min_agents_zero) -> None:
    """The lazy reproduce gives the same world as JaxLife's own: with births, with an extinction (still),
    for both respawn rules, and with MIN_AGENTS 0."""
    from evolutionary_neural_networks.world import stepper

    c = {**_config(), "ONLY_RESET_WHEN_NO_AGENTS": only_reset, "RESEED": "random"}  # JaxLife's random agents
    # JaxLife makes MIN_AGENTS agents alive at the start, so start from a populated world in every case.
    s0 = stepper.make_init(build_world(c, food=True, shares=shares))(jax.random.PRNGKey(1))
    if min_agents_zero:
        c = {**c, "MIN_AGENTS": 0}
    fast = build_world(c, food=True, shares=shares)
    slow = build_world(c, food=True, shares=shares)
    del slow.agent.reproduce  # back to JaxLife's own method

    def runner(world):
        def body(s, _):
            s, metrics = world.step(s, None)
            return s, (metrics["num_new_random"], metrics["num_new_childs"])

        return jax.jit(lambda s: jax.lax.scan(body, s, None, 150))

    (a, (respawn_a, births_a)), (b, (respawn_b, births_b)) = runner(fast)(s0), runner(slow)(s0)
    np.testing.assert_array_equal(respawn_a, respawn_b)
    np.testing.assert_array_equal(births_a, births_b)
    if "still" in shares:
        assert respawn_a.max() > 0  # the still agents starve and random agents replace them
    else:
        assert births_a.sum() > 0
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class _AlwaysReproduce:
    """A brain that asks to reproduce every step and does nothing else."""

    def __init__(self, config):
        self.config = config

    def initialize_carry(self, rng, input_shape):
        return jnp.zeros((1,))

    def init(self, rng, carry, obs):
        return {}

    def apply(self, params, carry, obs):
        from agent_brains.brain import logits_to_actions

        from evolutionary_neural_networks.brains.actions import action_logits_size

        return logits_to_actions(jnp.zeros(action_logits_size(self.config)).at[4].set(1.0), self.config), carry


def test_reproduction_needs_high_energy_and_always_costs_energy() -> None:
    from evolutionary_neural_networks.brains.mixed import MixedBrain
    from evolutionary_neural_networks.world import stepper

    c = _config()
    assert c["MAX_REPRODUCE_COST"] == 0.0 and c["REPRODUCE_COST"] > c["INITIAL_ENERGY"]
    world = build_world(c, food=True, shares={"still": 1.0})
    world.agent.network = MixedBrain({"always": _AlwaysReproduce(c)}, {"always": 1.0}, FOOD_ONLY_ACTIONS)
    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    a = ws.agent_states
    n = a.alive.shape[0]
    rich, poor = c["REPRODUCE_THRESHOLD"] + 4.0, c["REPRODUCE_THRESHOLD"] - 4.0
    alive = jnp.arange(n) < 2
    energy = jnp.array([rich, poor] + [0.0] * (n - 2))
    ws = ws.replace(agent_states=a.replace(alive=alive, energy=energy))

    nxt, m = world.step(ws, None)
    assert int(m["num_new_childs"]) == 1  # only the agent above the threshold had a child
    e = np.sort(np.asarray(nxt.agent_states.energy)[np.asarray(nxt.agent_states.alive)])[::-1]
    life = c["LIFE_COST"]
    np.testing.assert_allclose(e, [poor - life, rich - c["REPRODUCE_COST"] - life, c["INITIAL_ENERGY"]], rtol=1e-5)
    assert e.sum() < rich + poor - 2 * life  # the birth removed energy from the world


def test_reproduction_rules_refuse_settings_that_make_energy() -> None:
    from evolutionary_neural_networks.world.setup import reproduction_rules

    class Agent:
        act = None

    for bad in ({"REPRODUCE_COST": 30.0}, {"REPRODUCE_THRESHOLD": 40.0}, {"MAX_REPRODUCE_COST": 32.0}):
        with pytest.raises(ValueError):
            reproduction_rules(Agent(), {**_config(), **bad})


def _after_extinction(reseed, parents=None):
    """Kills every agent (slot i dies at age i) and steps once; returns (old state, new state)."""
    food = {"FOOD_SPAWN_PER_STEP": 4} if reseed is None else {"FOOD_SPAWN_PER_STEP": 4, "RESEED": reseed}
    if parents is not None:
        food["RESEED_PARENTS"] = parents
    config = food_world_config(food=food, num_agents=16, map_size=16, seed=0)
    if reseed is None:
        del config["RESEED"]  # an older config
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    a = ws.agent_states
    n = a.alive.shape[0]
    a = a.replace(alive=jnp.zeros(n, bool), energy=jnp.zeros(n), age=jnp.arange(n, dtype=jnp.float32))
    ws = ws.replace(agent_states=a)
    return config, a, jax.jit(lambda s: world.step(s, None)[0])(ws).agent_states


def _nearest_parent(old, new, i):
    """Slot of the old agent whose genome is closest to new agent i, and that distance."""
    g_old = np.asarray(old.genome_params["params"]["hebbian"]["l1"]["abcde"])
    g_new = np.asarray(new.genome_params["params"]["hebbian"]["l1"]["abcde"])[i]
    dist = np.abs(g_old - g_new).max(axis=(1, 2))
    return int(dist.argmin()), float(dist.min())


def test_extinction_reseeds_from_the_longest_lived() -> None:
    config, old, new = _after_extinction("evolved")
    alive = np.flatnonzero(np.asarray(new.alive))
    k = config["MIN_AGENTS"]
    assert len(alive) == k
    n = old.alive.shape[0]
    longest = set(range(n - k, n))  # slot i died at age i
    parents = {_nearest_parent(old, new, i) for i in alive}
    assert {p for p, _ in parents} == longest  # one child of each of the k longest-lived agents
    assert all(d < 10 * config["MUTATION_STD"] for _, d in parents)  # mutated copies, not new genomes
    assert np.all(np.asarray(new.energy)[alive] == config["INITIAL_ENERGY"]) and np.all(np.asarray(new.age)[alive] == 0)


def test_extinction_reseeds_from_only_the_best_parents() -> None:
    """With RESEED_PARENTS 2, the refilled agents descend from the 2 longest-lived agents only."""
    config, old, new = _after_extinction("evolved", parents=2)
    alive = np.flatnonzero(np.asarray(new.alive))
    n = old.alive.shape[0]
    assert len(alive) == config["MIN_AGENTS"] > 2
    assert {_nearest_parent(old, new, i)[0] for i in alive} == {n - 1, n - 2}


@pytest.mark.parametrize("reseed", ["random", None])
def test_extinction_adds_random_agents_when_asked_or_in_older_configs(reseed) -> None:
    config, old, new = _after_extinction(reseed)
    alive = np.flatnonzero(np.asarray(new.alive))
    assert len(alive) == config["MIN_AGENTS"]
    assert all(_nearest_parent(old, new, i)[1] > 10 * config["MUTATION_STD"] for i in alive)


def test_next_extinction_reseeds_from_the_newest_generation() -> None:
    """After a refill, older dead agents get age 0, so the next refill picks only from agents born since."""
    config = food_world_config(food={"FOOD_SPAWN_PER_STEP": 4}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    step = jax.jit(lambda s: world.step(s, None)[0])
    ws = world.initialize(jax.random.PRNGKey(0))
    n, k = ws.agent_states.alive.shape[0], config["MIN_AGENTS"]

    def kill_all(ws, age):
        return ws.replace(agent_states=ws.agent_states.replace(alive=jnp.zeros(n, bool), energy=jnp.zeros(n), age=age))

    ws = step(kill_all(ws, 100.0 + jnp.arange(n, dtype=jnp.float32)))  # old agents with high ages
    a = ws.agent_states
    alive = np.asarray(a.alive)
    assert alive.sum() == k and not np.any(np.asarray(a.age)[~alive])  # the old dead are forgotten
    # The new generation lives a short time (ages 1 to k), then all die again.
    young = np.flatnonzero(alive)
    # Other slots keep the ages that the world left in them (0 with the fix, 100 and more without it).
    age = a.age.at[jnp.asarray(young)].set(jnp.arange(1, k + 1, dtype=jnp.float32))
    before = kill_all(ws, age).agent_states
    after = step(kill_all(ws, age)).agent_states
    parents = {_nearest_parent(before, after, i)[0] for i in np.flatnonzero(np.asarray(after.alive))}
    assert parents == set(young.tolist())  # not the old agents with ages 100 and more


def test_evolved_reseed_rejects_partial_refills() -> None:
    """RESEED 'evolved' only supports extinction-only refills (ONLY_RESET_WHEN_NO_AGENTS=True)."""
    bad = {**_config(), "RESEED": "evolved", "ONLY_RESET_WHEN_NO_AGENTS": False}
    with pytest.raises(ValueError, match="ONLY_RESET_WHEN_NO_AGENTS"):
        build_world(bad, food=True, shares={"hebbian": 1.0})


def test_food_cues_poison_hurts_and_flips_on_schedule() -> None:
    """FOOD_CUES spawns Type A (1) and Type B (2); eating poison loses energy, and polarity flips every T steps."""
    c = _config(
        FOOD_PATCHES=0,
        FOOD_INITIAL_CELLS=40,
        FOOD_SPAWN_PER_STEP=2,
        FOOD_DECAY=0.0,
        FOOD_CUES=True,
        FOOD_CUE_FLIP_EVERY=4,
        FOOD_POISON_RATIO=1.0,
    )
    world = build_world(c, food=True, shares={"greedy": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    eg = np.asarray(ws.terrain.energy_gain)
    assert (eg == 1.0).sum() > 0 and (eg == 2.0).sum() > 0
    pol0 = float(ws.base_terrain.bits[2, 0])
    assert pol0 in (-1.0, 1.0)

    # Place agent 0 on a food cell and agent 1 on a poison cell; both eat.
    food_val, poison_val = (1.0, 2.0) if pol0 > 0 else (2.0, 1.0)
    fx, fy = np.argwhere(eg == food_val)[0]
    px, py = np.argwhere(eg == poison_val)[0]
    a = ws.agent_states
    n = a.alive.shape[0]
    cell = c["CELL_SIZE"]
    a = a.replace(
        alive=jnp.arange(n) < 2,
        energy=jnp.where(jnp.arange(n) < 2, 32.0, 0.0),
        pos_x=a.pos_x.at[0].set((fx + 0.5) * cell).at[1].set((px + 0.5) * cell),
        pos_y=a.pos_y.at[0].set((fy + 0.5) * cell).at[1].set((py + 0.5) * cell),
    )
    ws_test = ws.replace(agent_states=a)
    nxt, m = world.step(ws_test, None)
    # Agent 0 (food) gains energy and reports eat_gain > 0; agent 1 (poison) loses > 5 energy and reports eat_gain == 0.
    assert float(m["eat_gain"][0]) > 5.0 and float(m["eat_gain"][1]) == 0.0
    # After 3 more steps (total 4 steps), polarity flips cleanly.
    cur = nxt
    for _ in range(3):
        cur, _ = world.step(cur, None)
    assert float(cur.base_terrain.bits[2, 0]) == -pol0


def test_motor_flip_reverses_movement_and_flips_on_schedule() -> None:
    """MOTOR_FLIP multiplies movement by base_terrain.bits[2, 1..2] and negates both axes every T steps."""
    from agent_brains.brain import logits_to_actions

    from evolutionary_neural_networks.brains.actions import action_logits_size
    from evolutionary_neural_networks.brains.mixed import MixedBrain

    class _MoveEast:
        def __init__(self, cfg):
            self.cfg = cfg

        def initialize_carry(self, rng, input_shape):
            return jnp.zeros((1,))

        def init(self, rng, carry, obs):
            return {}

        def apply(self, params, carry, obs):
            return logits_to_actions(jnp.zeros(action_logits_size(self.cfg)).at[0].set(1.0), self.cfg), carry

    c = _config(FOOD_PATCHES=0, MOTOR_FLIP=True, MOTOR_FLIP_EVERY=3)
    world = build_world(c, food=True, shares={"still": 1.0})
    world.agent.network = MixedBrain({"east": _MoveEast(c)}, {"east": 1.0}, FOOD_ONLY_ACTIONS)
    ws = world.initialize(jax.random.PRNGKey(0))
    # Force (sx, sy) = (-1, +1) and place agent 0 in the middle of the map.
    bits = ws.base_terrain.bits.at[2, 1].set(-1.0).at[2, 2].set(1.0).at[2, 3].set(1.0)
    a = ws.agent_states
    n = a.alive.shape[0]
    mid = c["MAP_SIZE"] * c["CELL_SIZE"] / 2.0
    a = a.replace(
        alive=jnp.arange(n) == 0,
        energy=jnp.where(jnp.arange(n) == 0, 32.0, 0.0),
        pos_x=a.pos_x.at[0].set(mid),
        pos_y=a.pos_y.at[0].set(mid),
    )
    ws = ws.replace(base_terrain=ws.base_terrain.replace(bits=bits), agent_states=a)
    ws1, _ = world.step(ws, None)
    idx = int(np.flatnonzero(np.asarray(ws1.agent_states.alive))[0])
    assert float(ws1.agent_states.pos_x[idx]) == pytest.approx(mid - c["MOVE_SPEED"], abs=1e-4)
    ws2, _ = world.step(ws1, None)
    ws3, _ = world.step(ws2, None)
    # After step 3 (t: 0->1->2->3), signs flip to (+1, -1).
    assert float(ws3.base_terrain.bits[2, 1]) == 1.0 and float(ws3.base_terrain.bits[2, 2]) == -1.0


def test_food_cue_random_colours_vary_and_poison_matches_rule() -> None:
    """FOOD_CUE_RANDOM draws two per-episode colours in [-1, -0.25] U [0.25, 1] (>= 0.5 apart) and poisons one."""
    c = _config(
        FOOD_PATCHES=0,
        FOOD_INITIAL_CELLS=40,
        FOOD_SPAWN_PER_STEP=2,
        FOOD_DECAY=0.0,
        FOOD_CUES=True,
        FOOD_CUE_RANDOM=True,
        FOOD_CUE_FLIP_EVERY=0.0,
        FOOD_POISON_RATIO=0.25,
    )
    world = build_world(c, food=True, shares={"greedy": 1.0})
    seen_pairs = set()
    for s in range(6):
        ws = world.initialize(jax.random.PRNGKey(s))
        eg_a = float(ws.base_terrain.bits[2, 4])
        eg_b = float(ws.base_terrain.bits[2, 5])
        ca, cb = 2.0 * (eg_a - 1.0), 2.0 * (eg_b - 1.0)
        assert 0.25 - 1e-5 <= abs(ca) <= 1.0 + 1e-5 and 0.25 - 1e-5 <= abs(cb) <= 1.0 + 1e-5
        assert abs(ca - cb) >= 0.5 - 1e-5
        seen_pairs.add((round(ca, 3), round(cb, 3)))
    assert len(seen_pairs) >= 5  # colours vary across seeds

    ws = world.initialize(jax.random.PRNGKey(0))
    eg = np.asarray(ws.terrain.energy_gain)
    eg_a, eg_b = float(ws.base_terrain.bits[2, 4]), float(ws.base_terrain.bits[2, 5])
    pol = float(ws.base_terrain.bits[2, 0])
    food_eg, poison_eg = (eg_a, eg_b) if pol > 0 else (eg_b, eg_a)
    fx, fy = np.argwhere(np.isclose(eg, food_eg, atol=1e-4))[0]
    px, py = np.argwhere(np.isclose(eg, poison_eg, atol=1e-4))[0]
    a = ws.agent_states
    n = a.alive.shape[0]
    cell = c["CELL_SIZE"]
    a = a.replace(
        alive=jnp.arange(n) < 2,
        energy=jnp.where(jnp.arange(n) < 2, 32.0, 0.0),
        pos_x=a.pos_x.at[0].set((fx + 0.5) * cell).at[1].set((px + 0.5) * cell),
        pos_y=a.pos_y.at[0].set((fy + 0.5) * cell).at[1].set((py + 0.5) * cell),
    )
    nxt, m = world.step(ws.replace(agent_states=a), None)
    assert float(m["eat_gain"][0]) > 5.0 and float(m["eat_gain"][1]) == 0.0
    # After stepping, energy_gain stays unclipped on occupied cells (matches eg_a or eg_b).
    eg_nxt = np.asarray(nxt.terrain.energy_gain)
    occ = eg_nxt > 0.0
    assert occ.any()
    assert np.all(np.isclose(eg_nxt[occ], eg_a, atol=1e-4) | np.isclose(eg_nxt[occ], eg_b, atol=1e-4))


def _social_config(**food):
    settings = {
        "GROW_SOCIAL": True,
        "VISION_RANGE": 2,
        "HEAR_RANGE": 12.0,
        "FOOD_PATCHES": 0,
        "FOOD_SPAWN_PER_STEP": 0,
        "FOOD_INITIAL_CELLS": 0,
        "FOOD_DECAY": 0.0,
    }
    settings.update(food)
    config = food_world_config(food=settings, num_agents=16, map_size=16, seed=0)
    config["MIN_AGENTS"] = 0
    config["NO_BIRTHS"] = True
    config["ACT_SLOTS"] = 2
    return config


def test_mute_messages_does_not_leak_caller_position() -> None:
    """Mail 053: with MUTE_MESSAGES, a caller outside vision is not detectable and delivers 0 received messages."""
    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.world.setup import build_world

    def probe(mute: bool):
        config = _social_config(MUTE_MESSAGES=mute)
        world = build_world(
            config,
            food=True,
            shares={"forager": 1.0},
            allowed_actions=food_world_actions(config, allow_reproduce=False),
        )
        ws = world.initialize(jax.random.PRNGKey(0))
        a = ws.agent_states
        alive = jnp.arange(16) < 2
        px = a.pos_x.at[0].set(4.5 * 8).at[1].set(12.5 * 8)
        py = a.pos_y.at[0].set(4.5 * 8).at[1].set(12.5 * 8)
        a = a.replace(alive=alive, pos_x=px, pos_y=py, self_message=a.self_message.at[0, 0].set(0.9))
        ws = ws.replace(agent_states=a)
        own = jax.tree.map(lambda x: x[1], a)
        obs, _ = world.agent.collect_obs(own, 1, ws)
        return obs, config

    self_off = 4 + 11 + 8  # last_action (11) + id (8) after log-energy, log-age, x, y
    other_off = self_off + 16
    obs, config = probe(True)
    agents = np.asarray(obs.agents)
    assert np.all(agents[:, 2] == 0) and np.all(agents[:, 3] == 0)  # caller (8 cells away) not detectable
    assert np.all(agents[:, self_off:other_off] == 0)  # no received self-messages
    assert np.all(agents[:, other_off:] == 0)
    assert np.all(np.asarray(obs.self)[other_off:] == 0)
    assert obs.agents.shape == (config["AGENT_NUM_VIEW_AGENTS"], other_off + 16)  # input shapes unchanged
    # Control: without mute the same caller is audible beyond vision and its offset and message are delivered.
    obs_live, _ = probe(False)
    live = np.asarray(obs_live.agents)
    assert np.any(live[:, 2] != 0) or np.any(live[:, 3] != 0)
    assert np.abs(live[:, self_off:other_off]).max() > 0


def test_audible_actions_pulse_fast_slow_equal() -> None:
    """Eating emits the channel-0 pulse identically on the slow World.step and the fast arena step, on and off."""
    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.world.setup import build_world, fast_food_arena_step

    def run(audible: bool):
        config = _social_config(AUDIBLE_ACTIONS=audible)
        world = build_world(
            config,
            food=True,
            shares={"forager": 1.0},
            allowed_actions=food_world_actions(config, allow_reproduce=False),
        )
        carry = world.agent.network.initialize_carry(jax.random.PRNGKey(0), (config["HSIZE"],))
        tmpl = world.agent.network.init(jax.random.PRNGKey(0), carry, AgentObservation.dummy_obs(config))
        genome = {"type": jnp.int32(0), "params": tmpl["params"]}
        ws0 = world.initialize(jax.random.PRNGKey(0))
        a = ws0.agent_states
        alive = jnp.arange(16) < 2
        px = a.pos_x.at[0].set(4.5 * 8).at[1].set(5.5 * 8)
        py = a.pos_y.at[0].set(4.5 * 8).at[1].set(4.5 * 8)
        a = a.replace(alive=alive, pos_x=px, pos_y=py, energy=jnp.where(alive, 32.0, 0.0))
        terrain = ws0.terrain.replace(energy_amt=ws0.terrain.energy_amt.at[4, 4].set(32.0))
        gp = jax.tree.map(lambda x: jnp.broadcast_to(x, (16, *jnp.shape(x))), genome)
        ws_slow = ws0.replace(agent_states=a.replace(genome_params=gp), terrain=terrain, t=jnp.int32(ws0.t))
        ws_fast = ws0.replace(agent_states=a.replace(genome_params=None), terrain=terrain, t=jnp.int32(ws0.t))
        active = jax.tree.map(lambda x: jnp.broadcast_to(x, (2, *jnp.shape(x))), genome)
        step_fast = jax.jit(fast_food_arena_step(world, config, None))
        for _ in range(2):
            ws_slow, _ = world.step(ws_slow, None)
            ws_fast, _ = step_fast(ws_fast, active)
        return ws_slow, ws_fast

    slow_on, fast_on = run(True)
    np.testing.assert_allclose(
        np.asarray(slow_on.agent_states.self_message), np.asarray(fast_on.agent_states.self_message), rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(slow_on.agent_states.energy), np.asarray(fast_on.agent_states.energy), rtol=1e-5
    )
    # Additive pulse (mails 075/078): each eating step adds 1.0 to the channel-0 delta before tanh.
    expected = float(np.tanh(1.0 + float(np.tanh(1.0))))
    assert float(np.asarray(slow_on.agent_states.self_message)[0, 0]) == pytest.approx(expected)
    slow_off, fast_off = run(False)
    assert np.all(np.asarray(slow_off.agent_states.self_message) == 0)
    np.testing.assert_allclose(
        np.asarray(slow_off.agent_states.energy), np.asarray(fast_off.agent_states.energy), rtol=1e-5
    )


def test_audible_pulse_fast_slow_equal_without_social() -> None:
    """Mail 085 parity: AUDIBLE on with GROW_SOCIAL off, the fast step pulses channel 0 like the slow step."""
    from world.structs import AgentObservation  # JaxLife

    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.world.setup import build_world, fast_food_arena_step

    config = _social_config(AUDIBLE_ACTIONS=True, GROW_SOCIAL=False)
    world = build_world(
        config,
        food=True,
        shares={"forager": 1.0},
        allowed_actions=food_world_actions(config, allow_reproduce=False),
    )
    carry = world.agent.network.initialize_carry(jax.random.PRNGKey(0), (config["HSIZE"],))
    tmpl = world.agent.network.init(jax.random.PRNGKey(0), carry, AgentObservation.dummy_obs(config))
    genome = {"type": jnp.int32(0), "params": tmpl["params"]}
    ws0 = world.initialize(jax.random.PRNGKey(0))
    a = ws0.agent_states
    alive = jnp.arange(16) < 2
    px = a.pos_x.at[0].set(4.5 * 8).at[1].set(5.5 * 8)
    py = a.pos_y.at[0].set(4.5 * 8).at[1].set(4.5 * 8)
    a = a.replace(alive=alive, pos_x=px, pos_y=py, energy=jnp.where(alive, 32.0, 0.0))
    terrain = ws0.terrain.replace(energy_amt=ws0.terrain.energy_amt.at[4, 4].set(32.0))
    gp = jax.tree.map(lambda x: jnp.broadcast_to(x, (16, *jnp.shape(x))), genome)
    ws_slow = ws0.replace(agent_states=a.replace(genome_params=gp), terrain=terrain, t=jnp.int32(ws0.t))
    ws_fast = ws0.replace(agent_states=a.replace(genome_params=None), terrain=terrain, t=jnp.int32(ws0.t))
    active = jax.tree.map(lambda x: jnp.broadcast_to(x, (2, *jnp.shape(x))), genome)
    step_fast = jax.jit(fast_food_arena_step(world, config, None))
    for _ in range(2):
        ws_slow, _ = world.step(ws_slow, None)
        ws_fast, _ = step_fast(ws_fast, active)
    np.testing.assert_allclose(
        np.asarray(ws_slow.agent_states.self_message), np.asarray(ws_fast.agent_states.self_message), rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(ws_slow.agent_states.energy), np.asarray(ws_fast.agent_states.energy), rtol=1e-5
    )
    expected = float(np.tanh(1.0 + float(np.tanh(1.0))))  # two eating steps, brain delta masked to 0
    assert float(np.asarray(ws_slow.agent_states.self_message)[0, 0]) == pytest.approx(expected)


def test_audible_pulse_is_additive_free_and_poison_makes_none() -> None:
    """Mails 075/078: pulse adds to the brain channel-0 delta, charges no MESSAGE_COST; poison makes none."""
    from types import SimpleNamespace

    import jax.numpy as jnp
    from flax import struct

    from evolutionary_neural_networks.world.setup import audible_rules

    # Flax struct fakes with real `.replace` semantics, matching the diff shape `act_audible` edits
    # (mail 085: SimpleNamespace diffs have no `replace`, so this test always failed before).
    @struct.dataclass
    class _FakeAgents:
        self_message: jnp.ndarray

    @struct.dataclass
    class _FakeDiff:
        agent_states: _FakeAgents

    def wrapped_act(brain_ch0: float, eat_gain: float, alive: bool = True):
        agent = SimpleNamespace()

        def act(own_state, own_idx, world_state):
            diff_agents = _FakeAgents(self_message=jnp.zeros((2, 16), jnp.float32).at[1, 0].set(brain_ch0))
            diff = _FakeDiff(agent_states=diff_agents)
            return diff, {}, 0.0, None, 0.3, jnp.asarray(eat_gain, jnp.float32)

        agent.act = act
        audible_rules(agent, {"AUDIBLE_ACTIONS": True, "AUDIBLE_PULSE": 1.0})
        own = SimpleNamespace(alive=alive, self_message=jnp.zeros((16,), jnp.float32).at[0].set(0.1))
        diff, _, _, _, energy_cost, _ = agent.act(own, 1, None)
        return float(diff.agent_states.self_message[1, 0]), float(energy_cost)

    delta, cost = wrapped_act(0.5, eat_gain=2.0)
    assert delta == pytest.approx(1.5)  # brain 0.5 survives, pulse 1.0 added on top
    assert cost == pytest.approx(0.3)  # pulse alone charges no MESSAGE_COST (only message_other pays)
    delta_poison, _ = wrapped_act(0.5, eat_gain=0.0)  # poison bite: real eat_gain 0 after the cue rule
    assert delta_poison == pytest.approx(0.5)
    delta_dead, _ = wrapped_act(0.5, eat_gain=2.0, alive=False)
    assert delta_dead == pytest.approx(0.5)


def test_mute_with_audible_on_still_delivers_zero_received() -> None:
    """Mail 078: with MUTE_MESSAGES and AUDIBLE_ACTIONS both on, received messages still read 0."""
    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.world.setup import build_world

    config = _social_config(MUTE_MESSAGES=True, AUDIBLE_ACTIONS=True)
    world = build_world(
        config,
        food=True,
        shares={"forager": 1.0},
        allowed_actions=food_world_actions(config, allow_reproduce=False),
    )
    ws = world.initialize(jax.random.PRNGKey(0))
    a = ws.agent_states
    alive = jnp.arange(16) < 2
    px = a.pos_x.at[0].set(4.5 * 8).at[1].set(12.5 * 8)
    py = a.pos_y.at[0].set(4.5 * 8).at[1].set(12.5 * 8)
    a = a.replace(alive=alive, pos_x=px, pos_y=py, self_message=a.self_message.at[0, 0].set(0.9))
    ws = ws.replace(agent_states=a)
    obs, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[1], a), 1, ws)
    self_off = 4 + 11 + 8
    other_off = self_off + 16
    agents = np.asarray(obs.agents)
    assert np.all(agents[:, self_off:other_off] == 0)
    assert np.all(agents[:, other_off:] == 0)
    assert np.all(np.asarray(obs.self)[other_off:] == 0)


def test_mute_zeroes_bot_program_columns() -> None:
    """Mails 075/085: under MUTE bot program columns (3+BOT_MEMORY_SIZE:) read 0; bot memory stays."""

    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.world.setup import build_world

    def probe(mute: bool):
        config = _social_config(
            MUTE_MESSAGES=mute, PREDATORS=1, NUM_BOTS=1, BOT_STEP_RATIO=1, AGENT_NUM_VIEW_BOTS=1, PRED_BEHAVIOR="static"
        )
        world = build_world(
            config,
            food=True,
            shares={"forager": 1.0},
            allowed_actions=food_world_actions(config, allow_reproduce=False),
        )
        ws = world.initialize(jax.random.PRNGKey(0))
        a = ws.agent_states
        alive = jnp.arange(16) < 2
        px = a.pos_x.at[0].set(4.5 * 8)
        py = a.pos_y.at[0].set(4.5 * 8)
        a = a.replace(alive=alive, pos_x=px, pos_y=py)
        bots = ws.bot_states.replace(
            pos_x=ws.bot_states.pos_x.at[0].set(4.5 * 8),
            pos_y=ws.bot_states.pos_y.at[0].set(4.5 * 8),
            energy=ws.bot_states.energy.at[0].set(24.0),
            program=jnp.full_like(ws.bot_states.program, 0.7),
            memory=jnp.full_like(ws.bot_states.memory, 0.3),
        )
        ws = ws.replace(agent_states=a, bot_states=bots)
        obs, _ = world.agent.collect_obs(jax.tree.map(lambda x: x[0], a), 0, ws)
        return np.asarray(obs.bots)

    muted = probe(True)
    assert muted.shape[0] > 0
    memory_end = 3 + 16  # BOT_MEMORY_SIZE in jaxlife_config; program columns start here (mail 085)
    assert np.all(muted[:, memory_end:] == 0)
    np.testing.assert_allclose(muted[:, 3:memory_end], 0.3)  # bot memory is not a message channel
    live = probe(False)
    assert np.abs(live[:, 3:]).max() > 0  # control: program/memory columns visible without mute
    assert np.abs(live[:, memory_end:]).max() > 0


def test_audible_pulse_on_food_not_poison_integration() -> None:
    """One slow step: eating good food pulses channel 0; a poison bite (lethal taste world) does not."""
    from evolutionary_neural_networks.brains.actions import food_world_actions
    from evolutionary_neural_networks.world.setup import build_world

    def run(polarity: float, gain: float) -> float:
        config = _social_config(AUDIBLE_ACTIONS=True, FOOD_CUES=True, FOOD_CUE_RANDOM=False, FOOD_POISON_RATIO=2.0)
        world = build_world(
            config,
            food=True,
            shares={"forager": 1.0},
            allowed_actions=food_world_actions(config, allow_reproduce=False),
        )
        carry = world.agent.network.initialize_carry(jax.random.PRNGKey(0), (config["HSIZE"],))
        tmpl = world.agent.network.init(jax.random.PRNGKey(0), carry, _dummy_obs(world, config))
        genome = {"type": jnp.int32(0), "params": tmpl["params"]}
        ws = world.initialize(jax.random.PRNGKey(0))
        a = ws.agent_states
        alive = jnp.arange(16) < 2
        a = a.replace(
            alive=alive,
            pos_x=a.pos_x.at[0].set(4.5 * 8),
            pos_y=a.pos_y.at[0].set(4.5 * 8),
            energy=jnp.where(alive, 64.0, 0.0),
        )
        terrain = ws.terrain.replace(
            energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(32.0),
            energy_gain=jnp.zeros_like(ws.terrain.energy_gain).at[4, 4].set(gain),
        )
        base = ws.base_terrain.replace(bits=ws.base_terrain.bits.at[2, 0].set(polarity))
        gp = jax.tree.map(lambda x: jnp.broadcast_to(x, (16, *jnp.shape(x))), genome)
        ws = ws.replace(agent_states=a.replace(genome_params=gp), terrain=terrain, base_terrain=base, t=jnp.int32(ws.t))
        ws2, _ = world.step(ws, None)
        return float(np.asarray(ws2.agent_states.self_message)[0, 0])

    assert run(polarity=1.0, gain=1.0) == pytest.approx(float(np.tanh(1.0)))  # Type A good: eats, pulses
    assert run(polarity=-1.0, gain=1.0) == pytest.approx(0.0)  # Type A poison: bite makes no pulse


def _dummy_obs(world, config):
    from world.structs import AgentObservation  # JaxLife

    return AgentObservation.dummy_obs(config)
