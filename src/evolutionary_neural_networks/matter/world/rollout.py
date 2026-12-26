"""Batched rollouts of agent steps on the static or traced rate schedule (ADR 0012, layer 6)."""

import math

import jax
import jax.numpy as jnp

from sim.chemistry import Chemistry
from sim.step import pass_rates_for_ticks, rate_cycle_period

from .state import WorldConfig, WorldState
from .step import _active_step, _zero_metrics, step_world

# Static schedule only for small super-steps: k=1 (S=8) traces 8 step copies
# (30.2 s, 2.23 GB) against 7.4 s on the runtime-cond path.
MAX_STATIC_SUPER_STEPS = 2


def _static_step_fn(genomes, chem, brain, config, rate_start, ticks_per_step, period, step):
    """Return one static-schedule step function with a per-step barrier."""

    def static_step(carry: WorldState, sched, position_in_super: int):
        next_state, metrics = step(
            carry,
            genomes,
            chem,
            brain,
            config,
            rate_tick=sched,
            static_rate_mod=(rate_start + position_in_super * ticks_per_step) % period,
        )

        # Per-step barrier, as in the scan reference: without it the compiler
        # may fuse across steps and change float32 results by 1 ULP.
        def barrier(x):
            return jax.lax.optimization_barrier(x)

        return jax.tree.map(barrier, next_state), jax.tree.map(barrier, metrics)

    return static_step


def _run_steps_static_int(
    state,
    genomes,
    chem,
    brain,
    config,
    n_steps,
    count,
    super_steps,
    period,
    ticks_per_step,
    rate_start,
    rate_start_arr=None,
    step=step_world,
):
    """Run a static step count on the static schedule, scanning whole super-steps.

    `rate_start` fixes the static residues and `rate_start_arr` gives the schedule ticks; they agree modulo `period`.
    """
    rate_start_arr = jnp.asarray(rate_start if rate_start_arr is None else rate_start_arr, jnp.int32)
    ticks_arr = jnp.asarray(ticks_per_step, jnp.int32)
    static_step = _static_step_fn(genomes, chem, brain, config, rate_start, ticks_per_step, period, step)
    if n_steps <= 0:
        empty = {key: jnp.zeros((0,) + value.shape, value.dtype) for key, value in _zero_metrics(count).items()}
        return state, empty
    whole_blocks, tail_steps = divmod(n_steps, super_steps)
    final_state = state
    stacked = None
    if whole_blocks > 0:

        def block_body(carry: WorldState, block: jax.Array) -> tuple[WorldState, dict]:
            cur = carry
            block_metrics = []
            for position in range(super_steps):
                sched = rate_start_arr + (block * super_steps + position) * ticks_arr
                cur, metrics = static_step(cur, sched, position)
                block_metrics.append(metrics)
            stacked_block = jax.tree.map(lambda *leaves: jnp.stack(leaves), *block_metrics)
            return cur, stacked_block

        final_state, scan_stacked = jax.lax.scan(block_body, state, jnp.arange(whole_blocks, dtype=jnp.int32), unroll=1)
        stacked = jax.tree.map(lambda x: x.reshape((whole_blocks * super_steps,) + x.shape[2:]), scan_stacked)
    if tail_steps > 0:
        cur = final_state
        tail_metrics = []
        for position in range(tail_steps):
            sched = rate_start_arr + jnp.asarray((whole_blocks * super_steps + position) * ticks_per_step, jnp.int32)
            cur, metrics = static_step(cur, sched, position)
            tail_metrics.append(metrics)
        tail_stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *tail_metrics)
        final_state = cur
        if stacked is None:
            stacked = tail_stacked
        else:
            stacked = jax.tree.map(
                lambda first, second: jnp.concatenate([first, second], axis=0), stacked, tail_stacked
            )
    return final_state, stacked


def _run_steps_static_traced(
    state,
    genomes,
    chem,
    brain,
    config,
    n_steps,
    count,
    super_steps,
    period,
    ticks_per_step,
    rate_start,
    rate_start_arr=None,
    step=step_world,
):
    """Run a traced step count on the static schedule with two `fori_loop`s."""
    rate_start_arr = jnp.asarray(rate_start if rate_start_arr is None else rate_start_arr, jnp.int32)
    ticks_arr = jnp.asarray(ticks_per_step, jnp.int32)
    static_step = _static_step_fn(genomes, chem, brain, config, rate_start, ticks_per_step, period, step)
    n_steps_arr = jnp.maximum(jnp.asarray(n_steps, jnp.int32), jnp.int32(0))
    whole_blocks_t = n_steps_arr // super_steps
    tail_steps_t = n_steps_arr % super_steps

    def super_body(index: jax.Array, carry: tuple[WorldState, dict]) -> tuple[WorldState, dict]:
        cur_state, last_metrics = carry
        for position in range(super_steps):
            sched = rate_start_arr + (index * super_steps + position) * ticks_arr
            cur_state, last_metrics = static_step(cur_state, sched, position)
        return cur_state, last_metrics

    def tail_body(index: jax.Array, carry: tuple[WorldState, dict]) -> tuple[WorldState, dict]:
        # Plain cond path for the tail (at most S - 1 steps): one traced step
        # per iteration, so no S static copies are traced or run here.
        cur_state, _metrics = carry
        sched = rate_start_arr + (whole_blocks_t * super_steps + index) * ticks_arr
        return step(cur_state, genomes, chem, brain, config, rate_tick=sched)

    init = (state, _zero_metrics(count))
    after_blocks = jax.lax.fori_loop(jnp.zeros((), jnp.int32), whole_blocks_t, super_body, init)
    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), tail_steps_t, tail_body, after_blocks)


def _run_steps_fallback(state, genomes, chem, brain, config, n_steps, rate_start_tick, count, step):
    def scan_body(carry: WorldState, offset: jax.Array) -> tuple[WorldState, dict]:
        sched = (
            None if rate_start_tick is None else jnp.asarray(rate_start_tick, jnp.int32) + offset * config.physics_ticks
        )
        next_state, metrics = step(carry, genomes, chem, brain, config, rate_tick=sched)
        return next_state, metrics

    if isinstance(n_steps, int) and not isinstance(n_steps, bool):
        final_state, stacked = jax.lax.scan(scan_body, state, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)
        return final_state, stacked

    def fori_body(index: jax.Array, carry: tuple[WorldState, dict]) -> tuple[WorldState, dict]:
        sched = (
            None if rate_start_tick is None else jnp.asarray(rate_start_tick, jnp.int32) + index * config.physics_ticks
        )
        next_state, metrics = step(carry[0], genomes, chem, brain, config, rate_tick=sched)
        return next_state, metrics

    init = (state, _zero_metrics(count))
    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), jnp.asarray(n_steps, jnp.int32), fori_body, init)


def run_steps(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    n_steps,
    rate_start_tick=None,
    *,
    rate_start_mod: int | None = None,
) -> tuple[WorldState, dict]:
    """Run `n_steps` agent steps and return the final state and metrics.

    Static counts stack metrics. Traced counts return the last step. With rates on, integer `rate_start_tick` and
    super-step size `S = period // gcd(period, k)` at most `MAX_STATIC_SUPER_STEPS`, steps group into
    super-steps and each main-loop step forwards its residue as `static_rate_mod`, so no main-loop
    step needs a rate `cond`. The traced tail (at most `S - 1` steps) uses the plain cond path.
    Larger `S` and all other cases keep the plain scan / `fori_loop` fallback. Results are identical
    on both paths (proven by the step-speed tests); the gate only bounds compile cost.

    A traced `rate_start_tick` takes the static path when `rate_start_mod` gives its value modulo the rate period,
    so one compiled rollout serves every start with that residue.
    """
    return _run_steps(state, genomes, chem, brain, config, n_steps, rate_start_tick, rate_start_mod, step_world)


def _run_chunk(state, genomes, chem, brain, config, n_steps, *, rate_start_tick, rate_start_mod):
    """Let the caller check for death at chunk boundaries without a GPU readback on each step."""
    return _run_steps(state, genomes, chem, brain, config, n_steps, rate_start_tick, rate_start_mod, _active_step)


def _run_steps(state, genomes, chem, brain, config, n_steps, rate_start_tick, rate_start_mod, step):
    count = int(state.bodies.pos.shape[0])
    static_start = isinstance(rate_start_tick, int) and not isinstance(rate_start_tick, bool)
    if static_start:
        rate_start_mod = rate_start_tick
    if config.use_pass_rates and rate_start_tick is not None and rate_start_mod is not None:
        period = rate_cycle_period(pass_rates_for_ticks(config.physics_ticks))
        ticks_per_step = int(config.physics_ticks)
        super_steps = period // math.gcd(period, ticks_per_step)
        rate_start = int(rate_start_mod) % period
        rate_start_arr = jnp.asarray(rate_start_tick, jnp.int32)
        if super_steps <= MAX_STATIC_SUPER_STEPS:
            static_count = isinstance(n_steps, int) and not isinstance(n_steps, bool)
            run = _run_steps_static_int if static_count else _run_steps_static_traced
            return run(
                state,
                genomes,
                chem,
                brain,
                config,
                n_steps,
                count,
                super_steps,
                period,
                ticks_per_step,
                rate_start,
                rate_start_arr,
                step,
            )
    return _run_steps_fallback(state, genomes, chem, brain, config, n_steps, rate_start_tick, count, step)
