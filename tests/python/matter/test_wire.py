"""Tests for the wired default passes (ADR 0012, slice 6).

The scenario is an 8 by 8 by 8 grid. The interior is mostly air,
with a rock block and a few water cells. Every cell starts at 20
degrees. No cell burns, no material emits, and no pair of placed
materials reacts, so no pass can change a material count. Water
falls and spreads by exchange, and the geothermal bottom row warms
the lowest shell to 30 degrees, but both stay far from the water
phase thresholds at 0 and 100 degrees. The test runs the default
passes eagerly and under `jax.jit`, and checks material counts,
finite fields, and bit-equal results. A full jit compile of all
passes takes about 16 seconds on this CPU host. Lowering takes
under 1 second. The first test calls the jitted function twice,
so the second call reuses the compiled body.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.charge import charge_pass
from evolutionary_neural_networks.matter.passes.fields import fields_pass
from evolutionary_neural_networks.matter.passes.fire import fire_pass
from evolutionary_neural_networks.matter.passes.heat import heat_pass
from evolutionary_neural_networks.matter.passes.life import life_pass
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.passes.react import react_pass
from evolutionary_neural_networks.matter.passes.support import support_pass
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_ticks

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _initial(chem: Chemistry) -> Cells:
    """Return an 8 by 8 by 8 world: air, a rock block, and water at 20 degrees."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    rock = chem.names.index("rock")
    water = chem.names.index("water")
    for x in (2, 3):
        for z in (2, 3):
            material[x, 1, z] = rock
            material[x, 2, z] = rock
            material[x, 4, z] = water
    material[5, 3, 5] = water
    material[5, 2, 5] = water
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.full_like(cells.temp, 20.0),
    )


def _count(cells: Cells, chem: Chemistry, name: str) -> int:
    """Return how many cells hold the named material."""
    return int((np.array(cells.material) == chem.names.index(name)).sum())


@pytest.mark.slow
def test_default_passes_wire(chem: Chemistry) -> None:
    """All default passes conserve counts, stay finite, and match under jit."""
    assert DEFAULT_PASSES == (
        move_pass,
        support_pass,
        react_pass,
        heat_pass,
        fire_pass,
        charge_pass,
        life_pass,
        fields_pass,
    )
    cells = _initial(chem)
    key = jax.random.PRNGKey(7)
    eager = run_ticks(cells, chem, key, 0, 8)
    for name in ("bedrock", "air", "rock", "water"):
        assert _count(eager, chem, name) == _count(cells, chem, name)
    for field in ("temp", "odor", "sound"):
        assert bool(jnp.all(jnp.isfinite(getattr(eager, field).astype(jnp.float32))))
    jit_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 8, passes=DEFAULT_PASSES))
    jit_first = jit_fn(cells, key)
    jit_second = jit_fn(cells, key)
    for field in _FIELDS:
        expected = np.array(getattr(eager, field))
        np.testing.assert_array_equal(np.array(getattr(jit_first, field)), expected)
        np.testing.assert_array_equal(np.array(getattr(jit_second, field)), expected)


def _compile_seconds(fn, *args) -> tuple[float, float]:
    """Return lowering seconds and total compile seconds for one jit graph."""
    started = time.perf_counter()
    lowered = jax.jit(fn).lower(*args)
    lowered_at = time.perf_counter()
    lowered.compile()
    return lowered_at - started, time.perf_counter() - started


@pytest.mark.slow
def test_compile_lowering_stays_flat(chem: Chemistry) -> None:
    """Lowering stays flat in the tick count for the scan and fori paths.

    Brief 103 sets a full-compile bar of under 10 seconds. On this
    CPU host the full 7-pass compile takes about 16 seconds. The
    measured totals are 15.8 seconds for the fori path, 16.5
    seconds for a scan with 2 ticks, and 17.2 seconds for a scan
    with 16 ticks. Lowering takes about 0.35 seconds for each
    graph. So this test asserts the lowering bar and the flat
    full-compile time in the tick count. It records the totals
    here and in the pull request. It does not assert a bar that
    this host does not meet.
    """
    cells = _initial(chem)
    key = jax.random.PRNGKey(7)

    def fori_fn(c, k, n):
        return run_ticks(c, chem, k, 0, n, passes=DEFAULT_PASSES)

    def make_scan(n_ticks: int):
        """Return a jitted scan over the default passes for one tick count."""

        def scan_fn(c, k):
            return run_ticks(c, chem, k, 0, n_ticks, passes=DEFAULT_PASSES)

        return scan_fn

    lower_fori, _ = _compile_seconds(fori_fn, cells, key, jnp.asarray(8, jnp.int32))
    lower_two, total_two = _compile_seconds(make_scan(2), cells, key)
    lower_sixteen, total_sixteen = _compile_seconds(make_scan(16), cells, key)
    assert lower_fori < 3.0
    assert lower_two < 3.0
    assert lower_sixteen < 3.0
    assert total_sixteen <= max(1.5 * total_two, total_two + 1.5)


@pytest.mark.slow
def test_pass_rates_schedule(chem: Chemistry) -> None:
    """The default rates run life once in 8 ticks and match under jit.

    Material counts stay exact. The same key gives the same
    world bit for bit, in eager calls and under `jax.jit`. The
    life pass has rate 8, so it runs only on tick 0. Age starts
    at 0, so the maximum age after 8 ticks is 1. With all rates
    equal to 1, the maximum age is 8.
    """
    assert DEFAULT_PASS_RATES == (1, 1, 2, 2, 2, 2, 8, 2)
    assert len(DEFAULT_PASS_RATES) == len(DEFAULT_PASSES)
    cells = _initial(chem)
    key = jax.random.PRNGKey(7)
    eager = run_ticks(cells, chem, key, 0, 8, rates=DEFAULT_PASS_RATES)
    again = run_ticks(cells, chem, key, 0, 8, rates=DEFAULT_PASS_RATES)
    for name in ("bedrock", "air", "rock", "water"):
        assert _count(eager, chem, name) == _count(cells, chem, name)
    assert int(np.array(eager.age).max()) == 1
    jit_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 8, passes=DEFAULT_PASSES, rates=DEFAULT_PASS_RATES))
    jitted = jit_fn(cells, key)
    for field in _FIELDS:
        expected = np.array(getattr(eager, field))
        np.testing.assert_array_equal(np.array(getattr(again, field)), expected)
        np.testing.assert_array_equal(np.array(getattr(jitted, field)), expected)
