"""Metrics, reference brains, snapshots, and the food-v1 arena, on CPU with tiny worlds. Needs JaxLife."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import metrics, snapshot  # noqa: E402
from evolutionary_neural_networks.brains.reference import food_grid  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _config():
    return food_world_config(num_agents=16, map_size=16, seed=0)


@pytest.fixture(scope="module")
def world_and_state():
    world = build_world(_config(), food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def test_step_metrics_match_world(world_and_state) -> None:
    world, ws = world_and_state
    names = ("mlp", "greedy")
    keys = metrics.metric_keys(names)
    nxt, m = world.step(ws, None)
    vals = dict(zip(keys, np.asarray(metrics.step_metrics(ws, nxt, m, len(names))), strict=True))
    assert vals["food_eaten"] == pytest.approx(float(np.asarray(m["eat_gain"]).sum()), rel=1e-5)
    assert vals["count_mlp"] + vals["count_greedy"] == int(np.asarray(nxt.agent_states.alive).sum())
    assert vals["deaths"] == int(np.asarray(m["died"]).sum())


def test_food_grid_matches_jaxlife_observation(world_and_state) -> None:
    """Put food at a known offset from agent 0 and check that food_grid finds it at [dy, dx]."""
    world, ws = world_and_state
    c = world.agent.config
    a = jax.tree.map(lambda x: x[0], ws.agent_states)
    cx, cy = int(a.pos_x // c["CELL_SIZE"]), int(a.pos_y // c["CELL_SIZE"])
    dx, dy = 2, -3
    energy = jnp.zeros_like(ws.terrain.energy_amt).at[(cx + dx) % 16, (cy + dy) % 16].set(5.0)
    ws2 = ws.replace(terrain=ws.terrain.replace(energy_amt=energy))
    obs, _ = world.agent.collect_obs(a, 0, ws2)
    grid = np.asarray(food_grid(obs, c))
    r = c["TERRAIN_VIEW_RANGE"]
    assert grid[r + dy, r + dx] == 5.0 and grid.sum() == 5.0


def test_snapshot_round_trip(tmp_path, world_and_state) -> None:
    world, ws = world_and_state
    path = snapshot.save(
        tmp_path / "s.pkl", _config(), ("mlp", "greedy"), ws, {"step": 0}, shares={"mlp": 1.0, "greedy": 1.0}
    )
    data = snapshot.load(path)
    assert data["brain_types"] == ["mlp", "greedy"] and data["meta"] == {"step": 0}
    assert data["shares"] == {"mlp": 1.0, "greedy": 1.0}
    np.testing.assert_array_equal(data["world_state"].agent_states.energy, np.asarray(ws.agent_states.energy))


def test_arena_reference_brains() -> None:
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(food_world_config(num_agents=16, map_size=16), ("mlp",), steps=100)
    template = arena.template(jax.random.PRNGKey(0))
    genomes = [arena.genome(name, template) for name in ("still", "greedy", "greedy")]
    res = arena.run(genomes, seeds=[0, 1], batch=4)
    still, greedy_a, greedy_b = res.food.reshape(3, 2)
    assert np.all(still == 0)  # never eats
    assert np.all(greedy_a > 0)  # finds food
    np.testing.assert_array_equal(greedy_a, greedy_b)  # same genome, same seeds -> same result
    assert np.all(res.steps_alive <= 100)
