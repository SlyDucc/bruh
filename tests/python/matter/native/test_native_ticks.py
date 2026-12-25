"""The Rust schedule, batching and input checks against `run_ticks` (ADR 0037)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import assert_same_cells, random_cells

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter import native
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.fluids.flow import enable_flow
from evolutionary_neural_networks.matter.native import FLOW_FIELDS
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_rust_ticks, run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world
from evolutionary_neural_networks.scenarios.stage_common import random_population

GRID = Config(12, 8, 16)
KEY = jax.random.PRNGKey(11)


@pytest.mark.parametrize("rates, rate_tick", [(None, None), (DEFAULT_PASS_RATES, None), (DEFAULT_PASS_RATES, 6)])
def test_ticks_match_the_scheduler(chem, rates, rate_tick) -> None:
    cells = random_cells(chem, GRID, 5, patchy=True)
    expected = run_ticks(cells, chem, KEY, 13, 4, rates=rates, rate_tick=rate_tick)
    actual = run_rust_ticks(cells, chem, KEY, 13, 4, rates=rates, rate_tick=rate_tick)
    assert_same_cells(actual, expected)
    assert (actual.material != cells.material).any() and (actual.dig_progress != cells.dig_progress).any()


@pytest.mark.parametrize("ticks", [1, 3])
def test_fluid_ticks_match_the_scheduler(chem, ticks) -> None:
    cells = enable_flow(random_cells(chem, Config(12, 8, 8), 5), chem)
    expected, actual = (run(cells, chem, KEY, 0, ticks) for run in (run_ticks, run_rust_ticks))
    assert_same_cells(actual, expected)
    for name in FLOW_FIELDS:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
    assert np.any(actual.velocity_m_s)


def test_a_world_step_matches_jax(chem) -> None:
    """Compiled JAX rounds some values in another way than Rust, so compare within a few last bits."""
    brain = GrowingBrain(matter_brain_config())
    genomes = random_population(brain, 2, 0)
    positions = jnp.asarray([[3, 5, 3], [8, 5, 10]], jnp.int32)
    states = []
    for rust in (False, True):
        config = WorldConfig(grid=GRID, max_agents=2, physics_ticks=2, rust_physics=rust)
        state = init_world(config, chem, brain, KEY, positions, cells=random_cells(chem, GRID, 5, patchy=True))
        step = jax.jit(lambda state, config=config: step_world(state, genomes, chem, brain, config)[0])
        states.append(step(step(state)))
    expected, actual = states
    np.testing.assert_array_equal(actual.cells.material, expected.cells.material)
    np.testing.assert_array_equal(actual.bodies.pos, expected.bodies.pos)
    np.testing.assert_allclose(actual.bodies.energy, expected.bodies.energy, rtol=1e-5)
    np.testing.assert_allclose(*(np.asarray(state.cells.temp, np.float32) for state in states), rtol=0.01)


def test_a_compiled_batch_matches_single_worlds(chem) -> None:
    worlds = [random_cells(chem, GRID, seed) for seed in range(3)]
    keys, ticks = jax.random.split(KEY, 3), jnp.asarray([0, 5, 14], jnp.int32)

    def run(cells, key, tick):
        return run_rust_ticks(cells, chem, key, tick, 2, rates=DEFAULT_PASS_RATES)

    batch = jax.jit(jax.vmap(run))(jax.tree.map(lambda *leaves: jnp.stack(leaves), *worlds), keys, ticks)
    for index, cells in enumerate(worlds):
        single = run(cells, keys[index], ticks[index])
        assert_same_cells(jax.tree.map(lambda leaf, i=index: leaf[i], batch), single, f"world {index}")


def test_wrong_inputs_are_refused(chem) -> None:
    cells = random_cells(chem, GRID, 1)
    with pytest.raises(TypeError, match="material"):
        run_rust_ticks(cells.replace(material=cells.material.astype(jnp.int32)), chem, KEY, 0, 1)
    with pytest.raises(Exception, match="rate of at least 1"):
        run_rust_ticks(cells, chem, KEY, 0, 1, rates=(0,) * len(DEFAULT_PASS_RATES))
    with pytest.raises(ValueError, match="threefry"):
        run_rust_ticks(cells, chem, jax.random.key(0, impl="rbg"), 0, 1)


def test_a_library_older_than_its_sources_is_refused(chem, monkeypatch) -> None:
    monkeypatch.setattr(native, "_source_hash", lambda: "changed")
    native._register.cache_clear()
    assert not native.is_available()
    with pytest.raises(RuntimeError, match="older than its source files"):
        run_rust_ticks(random_cells(chem, GRID, 1), chem, KEY, 0, 1)
