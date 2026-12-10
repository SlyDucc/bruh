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


def _scripted_world(act_slots, *, eat_logit=1.0, still_logit=-1.0, push=0.0, allow_carry=False, max_per_cell=200.0):
    """A food world whose brain type 0 always uses `eat_logit`/`push` and type 1 always uses `still_logit`."""

    from agent_brains.brain import logits_to_actions

    from evolutionary_neural_networks.brains.actions import action_logits_size, food_world_actions
    from evolutionary_neural_networks.brains.mixed import MixedBrain

    class _Script:
        def __init__(self, cfg, eat, push):
            self.cfg, self.eat, self.push = cfg, eat, push

        def initialize_carry(self, rng, input_shape):
            return jnp.zeros((1,))

        def init(self, rng, carry, obs):
            return {}

        def apply(self, params, carry, obs):
            logits = jnp.zeros(action_logits_size(self.cfg)).at[2].set(self.push).at[3].set(self.eat)
            return logits_to_actions(logits, self.cfg), carry

    c = _config(
        FOOD_INITIAL_CELLS=0,
        FOOD_SPAWN_PER_STEP=0,
        FOOD_DECAY=0.0,
        FOOD_PATCHES=0,
        FOOD_MAX_PER_CELL=max_per_cell,
        ALLOW_CARRY=allow_carry,
    )
    c["MIN_AGENTS"] = 0
    c["NO_BIRTHS"] = True
    c["ACT_SLOTS"] = act_slots
    world = build_world(c, food=True, shares={"still": 1.0})
    brains = {"eat": _Script(c, eat_logit, push), "still": _Script(c, still_logit, push)}
    world.agent.network = MixedBrain(brains, {"eat": 1.0, "still": 1.0}, food_world_actions(c, allow_reproduce=False))
    return world, c


def _stacked_state(world, c, types, food=100.0, carried=0.0):
    ws = world.initialize(jax.random.PRNGKey(0))
    n = ws.agent_states.alive.shape[0]
    k = len(types)
    type_arr = jnp.zeros((n,), jnp.int32).at[:k].set(jnp.array(types, jnp.int32))
    gp = {**ws.agent_states.genome_params, "type": type_arr}
    slot = jnp.zeros_like(ws.agent_states.id).at[:k, -3:].set(jnp.array([1.0, carried, 1.0]))
    a = ws.agent_states.replace(
        alive=jnp.arange(n) < k,
        energy=jnp.where(jnp.arange(n) < k, 32.0, 0.0),
        age=jnp.zeros_like(ws.agent_states.age),
        pos_x=ws.agent_states.pos_x.at[:k].set(4.5 * c["CELL_SIZE"]),
        pos_y=ws.agent_states.pos_y.at[:k].set(4.5 * c["CELL_SIZE"]),
        genome_params=gp,
        id=jnp.where(jnp.arange(n)[:, None] < k, slot, ws.agent_states.id.at[:, -3:].set(0.0)),
    )
    t = ws.terrain.replace(energy_amt=jnp.zeros_like(ws.terrain.energy_amt).at[4, 4].set(food))
    return ws.replace(agent_states=a, terrain=t)


def test_stacked_eating_shares_the_cell_bite_fast_and_slow() -> None:
    """8 eaters on 100 food take 20 in total; agents with eat off do not dilute the share."""
    from evolutionary_neural_networks.world.setup import fast_food_arena_step

    for types in ([0] * 8, [0, 0, 0, 0, 1, 1, 1, 1]):
        seen = {}
        for fast in (False, True):
            world, c = _scripted_world(8)
            ws = _stacked_state(world, c, types)
            if fast:
                genome = {"type": jnp.array(types, jnp.int32), "params": {"eat": {}, "still": {}}}
                nxt, eat_k = fast_food_arena_step(world, c, None)(ws, genome)
                eaten = float(eat_k.sum())
            else:
                nxt, m = world.step(ws, None)
                eaten = float(np.asarray(m["eat_gain"])[:8].sum())
            energies = np.asarray(nxt.agent_states.energy[:8])
            assert eaten == pytest.approx(20.0, abs=1e-4)
            assert float(nxt.terrain.energy_amt[4, 4]) == pytest.approx(80.0, abs=1e-4)
            # Age 0 and no movement: each agent pays only LIFE_COST (0.25), so energy gains track the bite.
            assert float(energies.sum() - 8 * 32.0) == pytest.approx(eaten - 8 * 0.25, abs=1e-4)
            if types[-1] == 1:
                assert energies[0] > energies[7] + 4.0  # eaters gain 5, non-eaters gain nothing
            seen[fast] = (float(nxt.terrain.energy_amt[4, 4]), energies)
        assert seen[True][0] == pytest.approx(seen[False][0], abs=1e-4)
        np.testing.assert_allclose(seen[True][1], seen[False][1], rtol=1e-5, atol=1e-4)


def test_drop_onto_near_full_cell_keeps_the_remainder_carried() -> None:
    """Carrying 30 onto a cell with room for 10 drops 10; the other 20 stays in the slot."""
    from evolutionary_neural_networks.world.setup import fast_food_arena_step

    seen = {}
    for fast in (False, True):
        world, c = _scripted_world(1, eat_logit=-1.0, push=-1.0, allow_carry=True, max_per_cell=64.0)
        ws = _stacked_state(world, c, [0], food=54.0, carried=30.0)
        if fast:
            genome = {"type": jnp.array([0], jnp.int32), "params": {"eat": {}, "still": {}}}
            nxt, _ = fast_food_arena_step(world, c, None)(ws, genome)
        else:
            nxt, _m = world.step(ws, None)
        slot = np.asarray(nxt.agent_states.id[0, -3:])
        assert float(nxt.terrain.energy_amt[4, 4]) == pytest.approx(64.0, abs=1e-4)
        np.testing.assert_allclose(slot, [1.0, 20.0, 1.0], atol=1e-4)
        seen[fast] = (float(nxt.terrain.energy_amt[4, 4]), slot)
    assert seen[True][0] == pytest.approx(seen[False][0], abs=1e-4)
    np.testing.assert_allclose(seen[True][1], seen[False][1], atol=1e-4)


def test_simultaneous_drops_share_the_evolving_cell_room() -> None:
    """Two agents carrying 30 each drop onto a cell with room for 10: they share the room proportionally.

    With no same-cell eater the room stays 10 (5 each, 25 kept). With an eater on the cell whose shared bite
    frees room, the evolving room grows by the bite and the droppers share that instead. Fast and slow agree.
    """
    from evolutionary_neural_networks.world.setup import fast_food_arena_step

    cases = [
        # types, eat_logit, eater_is_first, expected_kept_per_dropper
        ([0, 0], -1.0, False, 25.0),
        ([0, 1, 1], 1.0, True, None),  # kept computed from EAT_RATE below
    ]
    for types, eat_logit, eater_is_first, kept in cases:
        seen = {}
        for fast in (False, True):
            world, c = _scripted_world(len(types), eat_logit=eat_logit, push=-1.0, allow_carry=True, max_per_cell=64.0)
            ws = _stacked_state(world, c, types, food=54.0, carried=30.0)
            if eater_is_first:
                # The eater carries nothing, so its push=-1 does not drop; it only eats.
                ws = ws.replace(agent_states=ws.agent_states.replace(id=ws.agent_states.id.at[0, -3:].set(0.0)))
                bite = min(float(c["EAT_RATE"]), 1.0) * 54.0
            else:
                bite = 0.0
            room_evol = 10.0 + bite
            dropped_total = min(60.0, room_evol)
            exp_kept = 30.0 - dropped_total / 2.0
            assert kept is None or exp_kept == pytest.approx(kept, abs=1e-9)
            if fast:
                genome = {"type": jnp.array(types, jnp.int32), "params": {"eat": {}, "still": {}}}
                nxt, _ = fast_food_arena_step(world, c, None)(ws, genome)
            else:
                nxt, _m = world.step(ws, None)
            terrain = float(nxt.terrain.energy_amt[4, 4])
            assert terrain == pytest.approx(54.0 - bite + dropped_total, abs=1e-4)
            slots = np.asarray(nxt.agent_states.id[:, -3:])
            dropper_rows = [1, 2] if eater_is_first else [0, 1]
            for r in dropper_rows:
                np.testing.assert_allclose(slots[r], [1.0, exp_kept, 1.0], atol=1e-4)
            if eater_is_first:
                np.testing.assert_allclose(slots[0], [0.0, 0.0, 0.0], atol=1e-4)
            # Conservation: what the droppers kept plus what landed on the cell is what they carried.
            landed = terrain - (54.0 - bite)
            assert float(slots[dropper_rows, 1].sum()) + landed == pytest.approx(60.0, abs=1e-4)
            seen[fast] = (terrain, slots[dropper_rows].copy())
        assert seen[True][0] == pytest.approx(seen[False][0], abs=1e-4)
        np.testing.assert_allclose(seen[True][1], seen[False][1], atol=1e-4)
