"""Check which passes run on which tick, and with which phase and key, on every path through `run_ticks`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.signals.fields import fields_pass
from evolutionary_neural_networks.matter.step import (
    DEFAULT_PASS_RATES,
    movement_passes,
    pass_rates_for_ticks,
    run_ticks,
)

pytestmark = pytest.mark.xdist_group("passes")

KEY = jax.random.PRNGKey(5)
RATES = (1, 2, 3, 1)


def _probe(index: int):
    """Return a pass that logs its phase in `charge` and one key byte in `burn`, in run order."""

    def log(cells, chem, key, phase):
        run = cells.age[index, 0, 0].astype(jnp.int32)
        at = (index, run // 8, run % 8)
        return cells.replace(
            age=cells.age.at[index, 0, 0].add(1),
            charge=cells.charge.at[at].set(jnp.asarray(phase, jnp.int8)),
            burn=cells.burn.at[at].set(jax.random.bits(key, (), jnp.uint8)),
        )

    return log


PROBES = tuple(_probe(index) for index in range(len(RATES)))


def _int32(value):
    return (value + (1 << 31)) % (1 << 32) - (1 << 31)


def _expected_log(start: int, ticks: int, rate_tick: int | None, rates=RATES):
    """Return `(phases, key bytes)` for each pass from the written schedule."""
    log = []
    for index, rate in enumerate(rates):
        entries = []
        for tick in range(start, start + ticks):
            schedule = _int32(tick if rate_tick is None else rate_tick + tick - start)
            if schedule % rate == 0:
                key = jax.random.fold_in(KEY, (tick * 16 + index) % (1 << 32))
                phase = tick % 8 if rate == 1 else schedule // rate % 8
                entries.append((phase, int(jax.random.bits(key, (), jnp.uint8))))
        log.append(entries)
    return log


def _log(cells):
    """Return the `(phase, key byte)` entries that each probe wrote."""
    log = []
    for index in range(len(PROBES)):
        count = int(cells.age[index, 0, 0])
        phases, keys = (np.asarray(field[index]).ravel()[:count].tolist() for field in (cells.charge, cells.burn))
        log.append(list(zip(phases, keys, strict=True)))
    return log


def _paths(cells, chem, start: int, ticks: int, rate_tick: int | None):
    """Yield `(name, final cells)` for every way to run the same ticks."""

    def run(cells, start, ticks, rate_tick, rates=RATES, **options):
        return run_ticks(cells, chem, KEY, start, ticks, PROBES, rates, rate_tick, **options)

    jit_start = jax.jit(run, static_argnums=(2, 4), static_argnames=("select_rates", "static_sched_mod"))
    residue = (start if rate_tick is None else rate_tick) % 6
    yield "eager", run(cells, start, ticks, rate_tick)
    yield "static", jax.jit(lambda c: run(c, start, ticks, rate_tick))(cells)
    yield "residue", jit_start(cells, start, ticks, rate_tick, static_sched_mod=residue)
    yield "traced start", jit_start(cells, start, ticks, rate_tick)
    yield "selected", jit_start(cells, start, ticks, rate_tick, select_rates=True)
    yield "traced count", jax.jit(run)(cells, start, ticks, rate_tick, jnp.asarray(RATES))


@pytest.mark.parametrize(
    ("start", "ticks", "rate_tick"),
    [(0, 5, None), (1, 4, None), (7, 15, None), (3, 14, 4), (2**31 - 1, 3, None), (71, 8, 2**31 - 3)],
)
def test_every_path_follows_the_written_schedule(chem, start, ticks, rate_tick) -> None:
    cells = initial_cells(Config(8, 8, 8), chem)
    expected = _expected_log(start, ticks, rate_tick)
    for name, out in _paths(cells, chem, start, ticks, rate_tick):
        assert _log(out) == expected, name


def test_same_residue_can_cross_the_signed_clock_limit(chem) -> None:
    cells = initial_cells(Config(8, 8, 8), chem)
    cells = cells.replace(odor=jnp.ones_like(cells.odor))

    @jax.jit
    def advance(state, clock):
        return run_ticks(state, chem, KEY, 0, 3, (fields_pass,), (3,), rate_tick=clock, static_sched_mod=1)

    # Ticks 1, 2, 3 run the pass once. INT32_MAX, INT32_MIN and INT32_MIN + 1 all skip it.
    assert jnp.all(advance(cells, 1).odor < cells.odor)
    np.testing.assert_array_equal(advance(cells, 2**31 - 1).odor, cells.odor)


def test_every_pass_runs_on_every_tick_without_rates(chem) -> None:
    out = run_ticks(initial_cells(Config(8, 8, 8), chem), chem, KEY, 6, 4, PROBES)
    assert _log(out) == _expected_log(6, 4, None, rates=(1,) * len(PROBES))


def test_slow_passes_do_not_scale_their_rates(chem) -> None:
    """A pass at rate 2 makes the same change in 8 ticks as 4 runs at rate 1 (ADR 0032)."""
    cells = initial_cells(Config(8, 8, 8), chem)
    cells = cells.replace(odor=jnp.ones_like(cells.odor))
    slow = run_ticks(cells, chem, KEY, 0, 8, passes=(fields_pass,), rates=(2,))
    fast = run_ticks(cells, chem, KEY, 0, 4, passes=(fields_pass,), rates=(1,))
    np.testing.assert_array_equal(np.asarray(slow.odor, np.float32), np.asarray(fast.odor, np.float32))

    seen = []

    def log_chemistry(state, chemistry, key, phase):
        seen.append(chemistry)
        return state

    run_ticks(cells, chem, KEY, 0, 16, passes=(log_chemistry,) * 2, rates=(1, 8))
    assert seen
    assert all(tables is chem for tables in seen)


def test_a_changed_site_loses_its_dig_progress(chem) -> None:
    cells = initial_cells(Config(8, 8, 8), chem)
    cells = cells.replace(dig_progress=jnp.full_like(cells.dig_progress, 2))

    def dig(cells, chem, key, phase):
        return cells.replace(material=cells.material.at[3, 3, 3].set(chem.names.index("soil")))

    out = run_ticks(cells, chem, KEY, 0, 1, (dig,))
    np.testing.assert_array_equal(out.dig_progress, cells.dig_progress.at[3, 3, 3].set(0))


def test_short_steps_keep_the_slow_passes_on_the_same_agent_steps() -> None:
    assert pass_rates_for_ticks(1) == (1, 1, 1, 1, 1, 1, 2, 1, 2)
    assert pass_rates_for_ticks(2) == (1, 1, 1, 1, 1, 1, 4, 1, 4)
    assert pass_rates_for_ticks(3) == (1, 1, 1, 1, 1, 1, 6, 1, 6)
    for ticks in (0, 4, 5):
        assert pass_rates_for_ticks(ticks) == DEFAULT_PASS_RATES


def test_sparse_movement_needs_room_for_a_block() -> None:
    assert len(movement_passes(1)) == len(DEFAULT_PASS_RATES)
    with pytest.raises(ValueError, match="capacity"):
        movement_passes(0)
