"""Hebbian brain tests inside built worlds and the arena."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")


from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _run(shares, steps=60):
    from evolutionary_neural_networks.world import stepper

    config = food_world_config(food={"FOOD_SPAWN_PER_STEP": 4, "FOOD_PATCHES": 2}, num_agents=4, map_size=8, seed=0)
    world = build_world(config, food=True, shares=shares)
    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    return jax.jit(lambda s: jax.lax.fori_loop(0, steps, lambda _, s: world.step(s, None)[0], s))(ws)


def test_hebbian_agents_learn_in_the_world() -> None:
    a = _run({"hebbian": 1.0}).agent_states
    alive = np.asarray(a.alive)
    w1 = np.asarray(a.hidden_state_params["hebbian"]["w1"])
    assert alive.any() and np.all(np.isfinite(w1))
    assert np.abs(w1[alive]).max() > 0  # their weights moved away from zero during life


def test_every_newborn_starts_from_zero() -> None:
    """At every step, children and random agents start with zero weights and no energy seen."""
    from evolutionary_neural_networks.world import stepper

    food = {"FOOD_SPAWN_PER_STEP": 4, "REPRODUCE_THRESHOLD": 40.0, "REPRODUCE_COST": 36.0}  # births come soon
    config = food_world_config(food=food, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})

    def body(s, _):
        s, _ = world.step(s, None)
        a, carry = s.agent_states, s.agent_states.hidden_state_params["hebbian"]
        newborn = a.alive & (a.age == 0)
        w = jnp.abs(carry["w1"]).max(axis=(1, 2)) + carry["started"]
        return s, (newborn.sum(), jnp.where(newborn, w, 0.0).max())

    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    _, (born, worst) = jax.jit(lambda s: jax.lax.scan(body, s, None, 300))(ws)
    assert int(born.sum()) > 0 and float(worst.max()) == 0.0


def test_old_snapshot_loads_with_memory_off(tmp_path) -> None:
    """A snapshot saved before the memory existed gets memory_off genes and an empty memory, and still runs."""
    from evolutionary_neural_networks import snapshot
    from evolutionary_neural_networks.world import stepper

    config = food_world_config(food={"FOOD_SPAWN_PER_STEP": 4}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    a = ws.agent_states
    genome = a.genome_params
    old_params = {k: v for k, v in genome["params"]["hebbian"].items() if k in ("l1", "l2")}  # rule only
    old_carry = {k: v for k, v in a.hidden_state_params["hebbian"].items() if k not in ("wr", "er", "h")}
    a = a.replace(
        genome_params={**genome, "params": {"hebbian": old_params}}, hidden_state_params={"hebbian": old_carry}
    )
    path = snapshot.save(tmp_path / "old.pkl", config, ["hebbian"], ws.replace(agent_states=a), {}, {"hebbian": 1})
    loaded = snapshot.load(path)["world_state"]
    params = loaded.agent_states.genome_params["params"]["hebbian"]
    assert not np.any(params["retain"]) and not np.any(params["lr"]["abcde"])
    assert not np.any(params["w1_0"]) and not np.any(params["w2_0"])
    assert jax.tree.structure(loaded) == jax.tree.structure(jax.device_get(ws))
    stepped = jax.jit(lambda s: jax.lax.fori_loop(0, 20, lambda _, s: world.step(s, None)[0], s))(loaded)
    assert np.all(np.isfinite(np.asarray(stepped.agent_states.energy)))


def test_hebbian_and_lstm_share_a_world() -> None:
    a = _run({"lstm": 0.5, "hebbian": 0.5}).agent_states
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(a.hidden_state_params["hebbian"]))


def test_arena_scores_a_hebbian_genome() -> None:
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(food_world_config(num_agents=16, map_size=16), ("hebbian",), steps=50)
    template = arena.template(jax.random.PRNGKey(0))
    res = arena.run([arena.genome("hebbian", template)], seeds=[0, 1], batch=2)
    assert np.all(np.isfinite(res.food)) and np.all(np.isfinite(res.final_energy))  # it runs; no score claimed


def test_hebbian_inputs_encode_cues_as_plus_and_minus() -> None:
    """With FOOD_CUES, Type A cells enter as +food/food_max and Type B cells enter as -food/food_max."""
    config = food_world_config(food={"FOOD_CUES": True, "FOOD_PATCHES": 0}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    c = world.agent.config
    a = jax.tree.map(lambda x: x[0], ws.agent_states)
    cx, cy = int(a.pos_x // c["CELL_SIZE"]), int(a.pos_y // c["CELL_SIZE"])
    e = jnp.zeros_like(ws.terrain.energy_amt).at[(cx + 1) % 16, cy].set(32.0).at[(cx - 1) % 16, cy].set(32.0)
    g = jnp.zeros_like(ws.terrain.energy_gain).at[(cx + 1) % 16, cy].set(1.0).at[(cx - 1) % 16, cy].set(2.0)
    ws2 = ws.replace(terrain=ws.terrain.replace(energy_amt=e, energy_gain=g))
    obs, _ = world.agent.collect_obs(a, 0, ws2)
    brain = world.agent.network.brains["hebbian"]
    inp = np.asarray(brain.inputs(obs))
    r = c["TERRAIN_VIEW_RANGE"]
    side = 2 * r + 1
    grid = inp[: side * side].reshape(side, side)
    assert len(inp) == side * side + 2
    assert grid[r, r + 1] == pytest.approx(0.5) and grid[r, r - 1] == pytest.approx(-0.5)
    assert grid[r, r] == 0.0


def test_hebbian_inputs_encode_random_cue_colours() -> None:
    """With FOOD_CUE_RANDOM, cells enter as colour * food / food_max and keep the 83-input shape."""
    config = food_world_config(
        food={"FOOD_CUES": True, "FOOD_CUE_RANDOM": True, "FOOD_PATCHES": 0}, num_agents=16, map_size=16, seed=0
    )
    world = build_world(config, food=True, shares={"hebbian": 1.0})
    ws = world.initialize(jax.random.PRNGKey(0))
    c = world.agent.config
    a = jax.tree.map(lambda x: x[0], ws.agent_states)
    cx, cy = int(a.pos_x // c["CELL_SIZE"]), int(a.pos_y // c["CELL_SIZE"])
    c_a, c_b = 0.8, -0.4
    e = jnp.zeros_like(ws.terrain.energy_amt).at[(cx + 1) % 16, cy].set(32.0).at[(cx - 1) % 16, cy].set(32.0)
    g = (
        jnp.zeros_like(ws.terrain.energy_gain)
        .at[(cx + 1) % 16, cy]
        .set(1.0 + 0.5 * c_a)
        .at[(cx - 1) % 16, cy]
        .set(1.0 + 0.5 * c_b)
    )
    ws2 = ws.replace(terrain=ws.terrain.replace(energy_amt=e, energy_gain=g))
    obs, _ = world.agent.collect_obs(a, 0, ws2)
    inp = np.asarray(world.agent.network.brains["hebbian"].inputs(obs))
    r = c["TERRAIN_VIEW_RANGE"]
    side = 2 * r + 1
    grid = inp[: side * side].reshape(side, side)
    assert len(inp) == side * side + 2
    assert grid[r, r + 1] == pytest.approx(0.5 * c_a, abs=1e-5)
    assert grid[r, r - 1] == pytest.approx(0.5 * c_b, abs=1e-5)
    assert grid[r, r] == 0.0
