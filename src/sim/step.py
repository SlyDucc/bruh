"""Run the configured passes in order (upstream ADR 0012, sections 3 and 9).

The world tick and pass position determine each key. A second clock can
control the pass rates. Native and JAX schedules use the same two clocks.
"""

import math
from typing import Protocol, cast

import jax
import jax.numpy as jnp
from jax.core import Tracer

from sim import native
from sim.biology.life import life_pass
from sim.cells import Cells, FluidCells
from sim.chemistry import Chemistry
from sim.chemistry.fire import cuda_fire_pass, fire_pass
from sim.chemistry.react import cuda_react_pass, react_pass
from sim.fluids.flow import flow_pass, refresh_flow
from sim.physics.charge import charge_pass, cuda_charge_pass
from sim.physics.heat import cuda_heat_pass, heat_pass
from sim.physics.moisture import moisture_pass
from sim.physics.move import move_pass, sparse_move_batch
from sim.physics.move.cuda import cuda_move_pass
from sim.physics.support import cuda_support_pass, support_pass
from sim.signals.fields import fields_pass


class Pass(Protocol):
    """A physics pass: one tick of one kind of change."""

    __name__: str

    def __call__(self, cells: Cells, chem: Chemistry, key: jax.Array, phase: int | jax.Array, /) -> Cells: ...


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
    moisture_pass,
)

# ADR 0032 rates, in DEFAULT_PASSES order. Each run makes the change for
# one tick, so a pass with rate 8 acts 8 times slower. This schedule is
# opt-in: callers pass it as rates=DEFAULT_PASS_RATES.
# Support runs every tick so unsupported solids fall one cell per
# move tick and re-support with no lag.
DEFAULT_PASS_RATES: tuple[int, ...] = (1, 1, 2, 2, 2, 2, 8, 2, 8)
_REFERENCE_PHYSICS_TICKS = 4


def pass_rates_for_ticks(physics_ticks: int, base_rates: tuple[int, ...] = DEFAULT_PASS_RATES) -> tuple[int, ...]:
    """Scale `base_rates` (calibrated for 4 physics ticks/step) down when `physics_ticks < 4`.

    Keeps slower passes such as `life_pass` on the same per-agent-step cadence (every 2 steps)
    at 1, 2, or 3 ticks per step, while leaving 4 or more ticks bit-identical to `base_rates`.
    With 0 ticks no pass runs, so the rates stay as they are.
    """
    ticks = int(physics_ticks)
    assert ticks >= 0
    if ticks == 0 or ticks >= _REFERENCE_PHYSICS_TICKS:
        return base_rates
    return tuple(max(1, (rate * ticks) // _REFERENCE_PHYSICS_TICKS) for rate in base_rates)


_CUDA_IMPLEMENTATIONS: dict[str, tuple[Pass, Pass]] = {
    "move": (move_pass, cuda_move_pass),
    "support": (support_pass, cuda_support_pass),
    "react": (react_pass, cuda_react_pass),
    "heat": (heat_pass, cuda_heat_pass),
    "fire": (fire_pass, cuda_fire_pass),
    "charge": (charge_pass, cuda_charge_pass),
}
CUDA_PASSES = tuple(_CUDA_IMPLEMENTATIONS)


def configured_passes(capacity: int | None, cuda_passes: tuple[str, ...] = ()) -> tuple[Pass, ...]:
    """Substitute selected implementations without changing pass indices, random keys, or rates."""
    if not cuda_passes:
        return movement_passes(capacity)
    if unknown := set(cuda_passes).difference(CUDA_PASSES):
        raise ValueError(f"Unknown CUDA passes: {sorted(unknown)}")
    if capacity is not None and "move" in cuda_passes:
        raise ValueError("CUDA movement and sparse movement are mutually exclusive")
    replacements = dict(_CUDA_IMPLEMENTATIONS[name] for name in cuda_passes)
    return tuple(replacements.get(fn, fn) for fn in movement_passes(capacity))


def movement_passes(capacity: int | None) -> tuple[Pass, ...]:
    """Use full-grid movement unless the caller supplies a sparse capacity."""
    if capacity is None:
        return DEFAULT_PASSES
    if capacity < 1:
        raise ValueError("capacity must be positive")

    def move(cells, chem, key, phase):
        if isinstance(cells, FluidCells):
            return flow_pass(cells, chem, key, phase)

        # Keep catalog names outside the transformed arguments.
        @jax.custom_batching.custom_vmap
        def single(state, rng, offset):
            return move_pass(state, chem, rng, offset)

        @single.def_vmap
        def batch(size, mapped, states, keys, phases):
            def expand(value, batched):
                return value if batched else jnp.broadcast_to(value, (size, *value.shape))

            states, keys, phases = jax.tree.map(expand, [states, keys, phases], mapped)
            result, _ = sparse_move_batch(states, chem, keys, phases, capacity)
            return result, jax.tree.map(lambda _: True, result)

        return single(cells, key, phase)

    move._is_move_pass = True  # ty: ignore[missing-attribute]
    return (move, *DEFAULT_PASSES[1:])


def _is_move_pass(pass_fn: Pass) -> bool:
    """Return whether `pass_fn` is the default or sparse movement pass."""
    return pass_fn is move_pass or bool(getattr(pass_fn, "_is_move_pass", False))


def rate_cycle_period(rates: tuple[int, ...] | None) -> int:
    """Return the tick period after which every pass rate schedule repeats.

    Returns 1 when `rates` is None (every pass runs every tick), else the
    least common multiple of the rates. Raises via assert if any rate is
    below 1, matching the validation in `run_tick`.
    """
    if rates is None:
        return 1
    assert all(rate >= 1 for rate in rates)
    return math.lcm(*rates)


def _static_sched_mod(static_sched_mod, rate_tick, tick) -> int | None:
    """Resolve the compile-time schedule residue, or None when it is traced.

    Precedence: an explicit `static_sched_mod`, then a Python-int
    `rate_tick`, then (only when `rate_tick` is None) a Python-int `tick`.
    Booleans never count as static residues.
    """
    if static_sched_mod is not None:
        return int(static_sched_mod)
    if rate_tick is not None and isinstance(rate_tick, int) and not isinstance(rate_tick, bool):
        return int(rate_tick)
    if rate_tick is None and isinstance(tick, int) and not isinstance(tick, bool):
        return int(tick)
    return None


def _native_ops(cells, chem, passes, key):
    if len(passes) > 16 or not native.enabled(cells, chem, key):
        return None
    ops = []
    for fn in passes:
        fn = next((base for base, cuda in _CUDA_IMPLEMENTATIONS.values() if fn is cuda), fn)
        if isinstance(cells, FluidCells) and (_is_move_pass(fn) or fn is flow_pass):
            ops.append(native.Operation.FLOW)
        else:
            op = next((i for i, candidate in enumerate(DEFAULT_PASSES) if fn is candidate), None)
            if op is None or (op == native.Operation.FIRE and "air" not in chem.names):
                return None
            ops.append(op)
    return tuple(ops)


def run_tick(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    tick: int | jax.Array,
    passes: tuple[Pass, ...] = DEFAULT_PASSES,
    rates: tuple[int, ...] | jax.Array | None = None,
    rate_tick: int | jax.Array | None = None,
    static_sched_mod: int | None = None,
    select_rates: bool = False,
) -> Cells:
    """Run one physics tick and return the new cells.

    Every pass receives the shared phase `tick % 8` as a traced
    int32 scalar. Pass `idx` in this tick receives the key folded
    from `key` with `tick * 16 + idx`. When `rates` is given, a
    pass with rate above 1 runs only when the tick is a multiple
    of its rate, and then receives phase `(sched // rate) % 8` so
    it visits every phase over its run ticks.

    A known schedule residue lets both implementations skip entire passes.
    The native scheduler tests a traced clock on the device. In the JAX
    scheduler `select_rates` selects results with `jnp.where` instead of
    using a separate `lax.cond` for each pass.

    `rates` can also be an int32 array of rates, each at least 1. Every pass
    is then gated at run time, so one compiled program serves all rates.
    """
    traced_rates = isinstance(rates, jax.Array)
    if rates is not None:
        assert len(rates) == len(passes)
        assert traced_rates or all(rate >= 1 for rate in rates)
    sched_mod = None if traced_rates else _static_sched_mod(static_sched_mod, rate_tick, tick)
    ops = _native_ops(cells, chem, passes, key)
    if ops:
        schedule = tick if rate_tick is None else rate_tick
        return native.run(cells, chem, key, tick, 1, ops, rates, schedule, sched_mod)
    tick_arr = jnp.asarray(tick, jnp.int32)
    sched_arr = tick_arr if rate_tick is None else jnp.asarray(rate_tick, jnp.int32)
    phase = tick_arr % 8
    original = previous = cells.material
    for idx, pass_fn in enumerate(passes):
        if isinstance(cells, FluidCells) and _is_move_pass(pass_fn):
            pass_fn = cast(Pass, flow_pass)
        rate = 1 if rates is None else rates[idx]
        run_now = None
        if not traced_rates and rate == 1:
            key_i = jax.random.fold_in(key, tick_arr * 16 + idx)
            cells = pass_fn(cells, chem, key_i, phase)
        elif sched_mod is not None:
            if sched_mod % rate != 0:
                continue
            key_i = jax.random.fold_in(key, tick_arr * 16 + idx)
            pass_phase = (sched_arr // rate) % 8
            cells = pass_fn(cells, chem, key_i, pass_phase)
        else:
            key_i = jax.random.fold_in(key, tick_arr * 16 + idx)
            # Traced rates can hold 1, and a pass with rate 1 follows the tick, not the schedule.
            pass_phase = jnp.where(rate == 1, phase, (sched_arr // rate) % 8)
            run_now = (sched_arr % rate) == 0
            cells = _gated_pass(cells, chem, pass_fn, key_i, pass_phase, run_now, select_rates)
        # Store each pass result once, because XLA CPU otherwise recomputes one pass inside every reader
        # in the next pass. Batched coarse fields then also round as an eager tick does.
        cells = jax.lax.optimization_barrier(cells)
        if pass_fn is flow_pass:
            previous = cells.material if run_now is None else jnp.where(run_now, cells.material, previous)
    return refresh_flow(cells.clear_changed_sites(original), chem, cells.material != previous)


def _gated_pass(cells, chem, pass_fn, key_i, pass_phase, run_now, select_rates: bool) -> Cells:
    """Run one rate-gated pass only when `run_now`: by `jnp.where` select, or by `lax.cond`."""
    if select_rates:
        ran = pass_fn(cells, chem, key_i, pass_phase)
        return jax.tree.map(lambda new, old: jnp.where(run_now, new, old), ran, cells)
    return jax.lax.cond(run_now, lambda c: pass_fn(c, chem, key_i, pass_phase), lambda c: c, cells)


def _is_traced(cells: Cells) -> bool:
    """Return whether the cells hold tracers, as under `jax.jit` or `vmap`."""
    return isinstance(cells.material, Tracer)


def _static_clock_safe(clock, residue, period, ticks) -> bool:
    """Check whether the initial residue predicts the schedule across signed int32 wrap."""
    if (1 << 32) % period == 0:
        return True
    if not isinstance(ticks, int):
        return False
    # For a traced clock, allow for the latest possible start with this residue.
    last = (1 << 31) - 1
    remaining = last - clock if isinstance(clock, int) else (last - residue) % period
    return ticks - 1 <= remaining


def _is_static_ticks(n_ticks, rates, base_mod) -> bool:
    """Return whether traced ticks can use the static unrolled schedule."""
    return (
        isinstance(n_ticks, int) and not isinstance(n_ticks, bool) and isinstance(rates, tuple) and base_mod is not None
    )


def _run_ticks_static(cells, chem, key, start_arr, n_ticks, passes, rates, rate_tick, base_mod):
    """Run traced ticks with a known schedule residue, unrolled over one rate period."""
    period = rate_cycle_period(rates)
    sched_base_arr = start_arr if rate_tick is None else jnp.asarray(rate_tick, jnp.int32)

    def tick_at(carry: Cells, tick_offset, residue: int) -> Cells:
        return run_tick(
            carry,
            chem,
            key,
            start_arr + tick_offset,
            passes,
            rates,
            rate_tick=None if rate_tick is None else sched_base_arr + tick_offset,
            static_sched_mod=residue % period,
        )

    if n_ticks <= period:
        for offset in range(n_ticks):
            cells = tick_at(cells, offset, base_mod + offset)
        return cells
    whole_cycles, tail = divmod(n_ticks, period)

    def cycle_body(carry: Cells, cycle: jax.Array) -> tuple[Cells, None]:
        out = carry
        for off in range(period):
            out = tick_at(out, cycle * period + off, base_mod + off)
        return out, None

    out, _ = jax.lax.scan(cycle_body, cells, jnp.arange(whole_cycles, dtype=jnp.int32), unroll=1)
    for off in range(tail):
        out = tick_at(out, whole_cycles * period + off, base_mod + off)
    return out


def _run_ticks_fori(cells, chem, key, start_arr, n_ticks, passes, rates, rate_tick, select_rates=False):
    def body(index: jax.Array, carry: Cells) -> Cells:
        sched = None if rate_tick is None else jnp.asarray(rate_tick, jnp.int32) + index
        return run_tick(carry, chem, key, start_arr + index, passes, rates, rate_tick=sched, select_rates=select_rates)

    return jax.lax.fori_loop(jnp.asarray(0, jnp.int32), jnp.asarray(n_ticks, jnp.int32), body, cells)


def _run_ticks_scan(cells, chem, key, start_arr, n_ticks, passes, rates, rate_tick, select_rates=False):
    """Run traced ticks with a static count as a `jax.lax.scan` with `unroll=1`."""

    def scan_body(carry: Cells, offset: jax.Array) -> tuple[Cells, None]:
        sched = None if rate_tick is None else jnp.asarray(rate_tick, jnp.int32) + offset
        out = run_tick(carry, chem, key, start_arr + offset, passes, rates, rate_tick=sched, select_rates=select_rates)
        return out, None

    out, _ = jax.lax.scan(scan_body, cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=1)
    return out


def run_ticks(
    cells: Cells,
    chem: Chemistry,
    key: jax.Array,
    start_tick: int | jax.Array,
    n_ticks: int | jax.Array,
    passes: tuple[Pass, ...] = DEFAULT_PASSES,
    rates: tuple[int, ...] | jax.Array | None = None,
    rate_tick: int | jax.Array | None = None,
    static_sched_mod: int | None = None,
    select_rates: bool = False,
) -> Cells:
    """Run `n_ticks` physics ticks from `start_tick` and return the cells.

    A static count and supported built-in passes use one native call.
    A traced count uses a JAX loop around `run_tick`. Other schedules
    keep the original Python loop, unrolled schedule, or JAX scan.
    The `rates` schedule of `run_tick` applies in every path.
    """
    traced = _is_traced(cells)
    schedule = start_tick if rate_tick is None else rate_tick
    base = _static_sched_mod(static_sched_mod, rate_tick, start_tick) if traced else None
    if base is not None and isinstance(rates, tuple):
        if not _static_clock_safe(schedule, base, rate_cycle_period(rates), n_ticks):
            base = None
    if isinstance(n_ticks, int) and n_ticks > 0:
        ops = _native_ops(cells, chem, passes, key)
        if ops:
            if rates is not None:
                assert len(rates) == len(ops)
                assert isinstance(rates, jax.Array) or all(rate >= 1 for rate in rates)
            return native.run(cells, chem, key, start_tick, n_ticks, ops, rates, schedule, base)
    start_arr = jnp.asarray(start_tick, jnp.int32)
    if not traced:
        for step_index in range(int(n_ticks)):
            sched = None if rate_tick is None else jnp.asarray(rate_tick, jnp.int32) + step_index
            cells = run_tick(
                cells, chem, key, start_arr + step_index, passes, rates, rate_tick=sched, select_rates=select_rates
            )
        return cells
    if _is_static_ticks(n_ticks, rates, base):
        return _run_ticks_static(cells, chem, key, start_arr, n_ticks, passes, rates, rate_tick, base)
    if isinstance(n_ticks, Tracer):
        return _run_ticks_fori(cells, chem, key, start_arr, n_ticks, passes, rates, rate_tick, select_rates)
    return _run_ticks_scan(cells, chem, key, start_arr, n_ticks, passes, rates, rate_tick, select_rates)
