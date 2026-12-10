"""Physics step: run the configured passes in order (ADR 0012, sections 3 and 9).

This module is layer 4. It imports layers 1 to 3 only.

Deviation from the ADR signature: the ADR shows a pass as
`Callable[[Cells, Chemistry, Array], Cells]` with no phase. This
step instead passes one shared block phase to every pass in a tick,
as `Pass = Callable[[Cells, Chemistry, Array, int], Cells]`. The
phase must agree across passes in a tick, because later passes
such as react use the same block phase as move. `run_tick` computes
`phase = tick % 8` once and passes that value to each pass. Each
pass also gets its own key by folding the tick and the pass index
into the step key, so one seed gives one world bit for bit.

Ticks run in a plain Python loop. A later performance slice may
replace the loop with a scan under the same pass interface.
"""

from collections.abc import Callable

import jax

from .cells import Cells
from .chemistry import Chemistry
from .passes.move import move_pass

Pass = Callable[[Cells, Chemistry, jax.Array, int], Cells]

DEFAULT_PASSES: tuple[Pass, ...] = (move_pass,)


def run_tick(
    cells: Cells, chem: Chemistry, key: jax.Array, tick: int, passes: tuple[Pass, ...] = DEFAULT_PASSES
) -> Cells:
    """Run one physics tick and return the new cells.

    Every pass receives the shared phase `tick % 8`. Pass `idx` in
    this tick receives the key folded from `key` with
    `tick * 16 + idx`.
    """
    phase = int(tick) % 8
    for idx, pass_fn in enumerate(passes):
        key_i = jax.random.fold_in(key, int(tick) * 16 + idx)
        cells = pass_fn(cells, chem, key_i, phase)
    return cells


def run_ticks(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    start_tick: int,
    n_ticks: int,
    passes: tuple[Pass, ...] = DEFAULT_PASSES,
) -> Cells:
    """Run `n_ticks` physics ticks from `start_tick` and return the cells."""
    for step_index in range(int(n_ticks)):
        cells = run_tick(cells, chem, key, int(start_tick) + step_index, passes)
    return cells
