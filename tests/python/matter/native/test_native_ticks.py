"""The Rust schedule, batching and input checks against `run_ticks` (ADR 0037)."""

import jax
import jax.numpy as jnp
import pytest
from _native_helpers import assert_same_cells, random_cells

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_rust_ticks, run_ticks

GRID = Config(12, 8, 16)
KEY = jax.random.PRNGKey(11)


@pytest.mark.parametrize("rates, rate_tick", [(None, None), (DEFAULT_PASS_RATES, None), (DEFAULT_PASS_RATES, 6)])
def test_ticks_match_the_scheduler(chem, rates, rate_tick) -> None:
    cells = random_cells(chem, GRID, 5, patchy=True)
    expected = run_ticks(cells, chem, KEY, 13, 4, rates=rates, rate_tick=rate_tick)
    actual = run_rust_ticks(cells, chem, KEY, 13, 4, rates=rates, rate_tick=rate_tick)
    assert_same_cells(actual, expected)
    assert (actual.material != cells.material).any() and (actual.dig_progress != cells.dig_progress).any()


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
