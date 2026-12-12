"""Food-only world tests for random food, patch food, and patch centres."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from world_helpers import _config, _State

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.food import RandomFood  # noqa: E402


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
