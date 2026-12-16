"""Contract tests for the static rate schedule of `run_ticks`.
Static `run_ticks`: zero runtime `cond`s in the tick loop, bit-exact vs the runtime-cond reference.
The `run_steps` siblings live in `test_step_speed.py`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _schedule_helpers import _assert_same_tree, _count_primitives

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick, run_ticks

pytestmark = pytest.mark.xdist_group("world")

SMALL_GRID = Config(4, 4, 4)


def _demo_cells(chem):
    """Return 4-cube cells with a few placed materials, for physics-level schedule tests."""
    cells = initial_cells(SMALL_GRID, chem)
    material = np.array(cells.material)
    placed = "1,1,1=wood 1,2,1=wood 2,2,1=wood 1,1,2=sand 1,2,2=sand 2,1,3=water"
    placed += " 2,2,3=water 3,3,3=rock 0,3,2=plant 3,1,3=oil 2,3,0=fire"
    for item in placed.split():
        coord_text, name = item.split("=")
        material[tuple(int(v) for v in coord_text.split(","))] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _reference_run_ticks(cells, chem, key, start_tick, n_ticks, passes, rates, traced_count: bool):
    """Reference ticks: a scan (or fori when `traced_count`) calling `run_tick` with a traced schedule."""
    start = jnp.asarray(start_tick, jnp.int32)

    def tick(carry, offset):
        return run_tick(carry, chem, key, start + offset, passes, rates, rate_tick=start + offset)

    if traced_count:
        zero = jnp.zeros((), jnp.int32)
        return jax.lax.fori_loop(zero, jnp.asarray(n_ticks, jnp.int32), lambda i, c: tick(c, i), cells)
    out, _ = jax.lax.scan(lambda c, o: (tick(c, o), None), cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=1)
    return out


def test_run_ticks_static_three_pass_two_ticks_bit_exact(chem) -> None:
    """Bit-exact static 3-pass `run_ticks` n=2 vs scan reference (6.7 s cold, 1.2 s warm)."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    new_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 2, passes=sub_passes, rates=sub_rates, rate_tick=0))
    ref_fn = jax.jit(lambda c, k: _reference_run_ticks(c, chem, k, 0, 2, sub_passes, sub_rates, False))
    _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), "3-pass static run_ticks n_ticks=2")


@pytest.mark.slow
def test_run_ticks_static_one_tick_bit_exact(chem) -> None:
    """Static 8-pass `run_ticks` n=1 vs reference (slow). Fast sibling: 3-pass test."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    new_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 1, rates=DEFAULT_PASS_RATES, rate_tick=0))
    ref_fn = jax.jit(lambda c, k: _reference_run_ticks(c, chem, k, 0, 1, DEFAULT_PASSES, DEFAULT_PASS_RATES, False))
    _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), "static run_ticks n_ticks=1")


@pytest.mark.parametrize("n_ticks", [1, pytest.param(19, marks=pytest.mark.slow)])
def test_run_ticks_static_schedule_has_zero_runtime_conds(chem, n_ticks) -> None:
    """Static `run_ticks` traces with zero conds (n_ticks=1 default, 19 slow)."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)

    def fn(c, k, n=n_ticks):
        return run_ticks(c, chem, k, 0, n, rates=DEFAULT_PASS_RATES, rate_tick=0)

    traced = jax.make_jaxpr(fn)(cells, key)
    conds = _count_primitives(traced.jaxpr, {}).get("cond", 0)
    assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"


@pytest.mark.slow
def test_run_ticks_sandbox_traced_bit_exact(chem) -> None:
    """Sandbox traced start, 3 passes, 1 tick vs scan reference (slow). Fast sibling: 3-pass test."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 1, passes=sub_passes, rates=sub_rates))
    sandbox_ref = jax.jit(lambda c, k, t: _reference_run_ticks(c, chem, k, t, 1, sub_passes, sub_rates, False))
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced")


@pytest.mark.parametrize("n_ticks", [1, pytest.param(2, marks=pytest.mark.slow)])
def test_run_ticks_traced_fori_bit_exact(chem, n_ticks) -> None:
    """Traced 3-pass `run_ticks` vs fori reference. Default n=1 (7.2 s cold, 1.2 s warm); n=2 slow."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    new_fn = jax.jit(lambda c, k, t, m: run_ticks(c, chem, k, t, m, passes=sub_passes, rates=sub_rates, rate_tick=t))
    ref_fn = jax.jit(lambda c, k, t, m: _reference_run_ticks(c, chem, k, t, m, sub_passes, sub_rates, True))
    count, start = jnp.asarray(n_ticks, jnp.int32), jnp.asarray(2, jnp.int32)
    _assert_same_tree(new_fn(cells, key, start, count), ref_fn(cells, key, start, count), "traced ticks")


@pytest.mark.slow
def test_run_ticks_bit_exact_full_slow(chem) -> None:
    """Static 8-pass `run_ticks` n {1,4,8,12,19} + traces (slow). Fast siblings: 3-pass test, n=1 trace."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    passes, rates = DEFAULT_PASSES, DEFAULT_PASS_RATES
    for n_ticks in (1, 4, 8, 12, 19):
        new_fn = jax.jit(lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=rates, rate_tick=0))
        ref_fn = jax.jit(lambda c, k, n=n_ticks: _reference_run_ticks(c, chem, k, 0, n, passes, rates, False))
        _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), f"static run_ticks n_ticks={n_ticks}")
        traced = jax.make_jaxpr(lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=rates, rate_tick=0))(
            cells, key
        )
        conds = _count_primitives(traced.jaxpr, {}).get("cond", 0)
        assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"
        jax.clear_caches()


@pytest.mark.slow
def test_run_ticks_traced_patterns_full_slow(chem) -> None:
    """Traced patterns: 12-tick sandbox + 7-tick fori (slow). Fast siblings: fori n=1 param, 3-pass test."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    passes, rates = DEFAULT_PASSES, DEFAULT_PASS_RATES
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 12, passes=passes, rates=rates))
    sandbox_ref = jax.jit(lambda c, k, t: _reference_run_ticks(c, chem, k, t, 12, passes, rates, False))
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced start")
    traced_new = jax.jit(lambda c, k, t, m: run_ticks(c, chem, k, t, m, rates=rates, rate_tick=t))
    traced_ref = jax.jit(lambda c, k, t, m: _reference_run_ticks(c, chem, k, t, m, passes, rates, True))
    start2, count = jnp.asarray(2, jnp.int32), jnp.asarray(7, jnp.int32)
    _assert_same_tree(traced_new(cells, key, start2, count), traced_ref(cells, key, start2, count), "traced ticks")
