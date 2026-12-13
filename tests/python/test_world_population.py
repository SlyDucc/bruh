"""World tests for mixed populations, reproduction, and extinction reseeding."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from world_helpers import _config

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.brains.actions import FOOD_ONLY_ACTIONS  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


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
