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
compiles under `jax.jit`. `run_ticks` has two paths with the same
result. Eager calls run the ticks in a plain Python loop. Traced
calls (under `jax.jit`) run them as an unrolled `jax.lax.scan` over
the tick indices, or as a `jax.lax.fori_loop` when the tick count
itself is traced. The scan path exists because XLA on CPU compiles
a `while_loop` body of one move pass pathologically slowly (over
280 seconds for 2 ticks in a probe, against about 6 seconds for
the same body unrolled in a scan), while the unrolled scan gives
bit-identical cells and compiles in linear time in the tick count.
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

Pass = Callable[[Cells, Chemistry, jax.Array, int | jax.Array], Cells]

# ADR 0012 section 3 order. The support pass (order 2) arrives in a
# later slice, so the defaults skip it for now.
DEFAULT_PASSES: tuple[Pass, ...] = (
    move_pass,
    react_pass,
    heat_pass,
    fire_pass,
    charge_pass,
    life_pass,
    fields_pass,
)


def run_tick(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    tick: int | jax.Array,
    passes: tuple[Pass, ...] = DEFAULT_PASSES,
) -> Cells:
    """Run one physics tick and return the new cells.

    Every pass receives the shared phase `tick % 8` as a traced
    int32 scalar. Pass `idx` in this tick receives the key folded
    from `key` with `tick * 16 + idx`.
    """
    tick_arr = jnp.asarray(tick, jnp.int32)
    phase = tick_arr % 8
    for idx, pass_fn in enumerate(passes):
        key_i = jax.random.fold_in(key, tick_arr * 16 + idx)
        cells = pass_fn(cells, chem, key_i, phase)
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
) -> Cells:
    """Run `n_ticks` physics ticks from `start_tick` and return the cells.

    Eager calls loop in Python over `run_tick`, which folds each
    tick from `start_tick`. Traced calls use an unrolled scan over
    the tick offsets (or a `fori_loop` when `n_ticks` is traced),
    so `jax.jit(run_ticks)` gives the same cells as the eager loop.
    """
    start_arr = jnp.asarray(start_tick, jnp.int32)
    if _is_traced(cells):
        if isinstance(n_ticks, jax.core.Tracer):

            def body(index: jax.Array, carry: Cells) -> Cells:
                return run_tick(carry, chem, key, start_arr + index, passes)

            return jax.lax.fori_loop(
                jnp.asarray(0, jnp.int32),
                jnp.asarray(n_ticks, jnp.int32),
                body,
                cells,
            )

        def scan_body(carry: Cells, offset: jax.Array) -> tuple[Cells, None]:
            return run_tick(carry, chem, key, start_arr + offset, passes), None

        out, _ = jax.lax.scan(scan_body, cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=True)
        return out
    for step_index in range(int(n_ticks)):  # type: ignore[arg-type]
        cells = run_tick(cells, chem, key, start_arr + step_index, passes)
    return cells
