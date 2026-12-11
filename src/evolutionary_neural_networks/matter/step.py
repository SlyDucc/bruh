"""Physics step: run the configured passes in order (ADR 0012, sections 3 and 9).

This module is layer 4. It imports layers 1 to 3 only.

Deviation from the ADR signature: the ADR shows a pass as
`Callable[[Cells, Chemistry, Array], Cells]` with no phase. This
step instead passes one shared block phase to every pass in a tick,
as `Pass = Callable[[Cells, Chemistry, Array, int | Array], Cells]`.
The phase must agree across passes in a tick, because later passes
such as react use the same block phase as move. `run_tick` computes
`phase = tick % 8` once, as a traced int32 scalar, and passes that
value to each pass. Each pass also gets its own key by folding the
tick and the pass index into the step key, so one seed gives one
world bit for bit.

The tick may be a Python int or a traced int32 scalar. No Python
control flow depends on a tick value in `run_tick`, so one tick
compiles under `jax.jit`. `run_ticks` has two traced paths with
the same result. A static tick count runs as a `jax.lax.scan`
with `unroll=1`, so the compiled body does not grow with the tick
count. A traced tick count runs as a `jax.lax.fori_loop`. Eager
calls run the ticks in a plain Python loop.

An optional `rates` tuple gives one run rate per pass (ADR 0012
section 4). The default `None` runs every pass on every tick. A
rate above 1 runs its pass only on ticks that are multiples of
the rate, under a `jax.lax.cond` on the traced tick.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from .cells import Cells
from .chemistry import Chemistry
from .passes.charge import charge_pass
from .passes.fields import fields_pass
from .passes.fire import fire_pass
from .passes.heat import heat_pass
from .passes.life import life_pass
from .passes.move import move_pass
from .passes.react import react_pass
from .passes.support import support_pass

Pass = Callable[[Cells, Chemistry, jax.Array, int | jax.Array], Cells]

# ADR 0012 section 3 order.
DEFAULT_PASSES: tuple[Pass, ...] = (
    move_pass,
    support_pass,
    react_pass,
    heat_pass,
    fire_pass,
    charge_pass,
    life_pass,
    fields_pass,
)

# ADR 0012 section 4 point 4 rates, in DEFAULT_PASSES order. This
# schedule is opt-in: callers pass it as rates=DEFAULT_PASS_RATES.
# Support runs every tick so unsupported solids fall one cell per
# move tick and re-support with no lag.
DEFAULT_PASS_RATES: tuple[int, ...] = (1, 1, 2, 2, 2, 2, 8, 2)


def run_tick(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    tick: int | jax.Array,
    passes: tuple[Pass, ...] = DEFAULT_PASSES,
    rates: tuple[int, ...] | None = None,
    rate_tick: int | jax.Array | None = None,
) -> Cells:
    """Run one physics tick and return the new cells.

    Every pass receives the shared phase `tick % 8` as a traced
    int32 scalar. Pass `idx` in this tick receives the key folded
    from `key` with `tick * 16 + idx`. When `rates` is given, a
    pass with rate above 1 runs only when the tick is a multiple
    of its rate, and then receives phase `(sched // rate) % 8` so
    it visits every phase over its run ticks.
    """
    if rates is not None:
        assert len(rates) == len(passes)
        assert all(rate >= 1 for rate in rates)
    tick_arr = jnp.asarray(tick, jnp.int32)
    sched_arr = tick_arr if rate_tick is None else jnp.asarray(rate_tick, jnp.int32)
    phase = tick_arr % 8
    for idx, pass_fn in enumerate(passes):
        key_i = jax.random.fold_in(key, tick_arr * 16 + idx)
        if rates is None or rates[idx] == 1:
            cells = pass_fn(cells, chem, key_i, phase)
        else:
            rate = rates[idx]
            pass_phase = (sched_arr // rate) % 8
            cells = jax.lax.cond(
                (sched_arr % rate) == 0,
                lambda c, fn=pass_fn, k=key_i, ph=pass_phase: fn(c, chem, k, ph),
                lambda c: c,
                cells,
            )
    return cells


def _is_traced(cells: Cells) -> bool:
    """Return whether the cells hold tracers, as under `jax.jit` or `vmap`."""
    return isinstance(cells.material, jax.core.Tracer)


def run_ticks(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    start_tick: int | jax.Array,
    n_ticks: int | jax.Array,
    passes: tuple[Pass, ...] = DEFAULT_PASSES,
    rates: tuple[int, ...] | None = None,
    rate_tick: int | jax.Array | None = None,
) -> Cells:
    """Run `n_ticks` physics ticks from `start_tick` and return the cells.

    Eager calls loop in Python over `run_tick`, which folds each
    tick from `start_tick`. Traced calls use a scan with
    `unroll=1` over the tick offsets, or a `fori_loop` when
    `n_ticks` is traced, so `jax.jit(run_ticks)` gives the same
    cells as the eager loop. The `rates` schedule of `run_tick`
    applies in every path.
    """
    start_arr = jnp.asarray(start_tick, jnp.int32)
    if _is_traced(cells):
        if isinstance(n_ticks, jax.core.Tracer):

            def body(index: jax.Array, carry: Cells) -> Cells:
                sched = None if rate_tick is None else jnp.asarray(rate_tick, jnp.int32) + index
                return run_tick(carry, chem, key, start_arr + index, passes, rates, rate_tick=sched)

            return jax.lax.fori_loop(
                jnp.asarray(0, jnp.int32),
                jnp.asarray(n_ticks, jnp.int32),
                body,
                cells,
            )

        def scan_body(carry: Cells, offset: jax.Array) -> tuple[Cells, None]:
            sched = None if rate_tick is None else jnp.asarray(rate_tick, jnp.int32) + offset
            return run_tick(carry, chem, key, start_arr + offset, passes, rates, rate_tick=sched), None

        out, _ = jax.lax.scan(scan_body, cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=1)
        return out
    for step_index in range(int(n_ticks)):  # type: ignore[arg-type]
        sched = None if rate_tick is None else jnp.asarray(rate_tick, jnp.int32) + step_index
        cells = run_tick(cells, chem, key, start_arr + step_index, passes, rates, rate_tick=sched)
    return cells
