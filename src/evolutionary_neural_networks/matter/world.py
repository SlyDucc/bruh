"""Agent step and rollout for the material world (ADR 0012, slice 7).

This module is layer 6. It joins matter layers 1 to 5 with the brain
adapter in `brains/io.py`. One agent step senses, applies the brains,
resolves agent actions, runs `physics_ticks` physics ticks, resolves
burial and body effects, and reports metrics. A static step count runs
as a scan with `unroll=1`, so compile time stays flat in the step
count. A traced step count runs as a `fori_loop`. This module names
no material.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np

from ..brains.io import BrainObs
from .agents.actions import apply_actions
from .agents.bodies import (
    Bodies,
    BodyConfig,
    apply_body_effects,
    compute_grounded,
    is_passable,
    resolve_burial,
    signal_width,
)
from .agents.senses import sense_all
from .cells import Cells, Config, initial_cells
from .chemistry import Chemistry
from .step import DEFAULT_PASS_RATES, rate_cycle_period, run_ticks


@dataclass(frozen=True)
class WorldConfig:
    """Frozen world constants: grid, body constants, and step counts."""

    grid: Config
    body: BodyConfig = field(default_factory=BodyConfig)
    max_agents: int = 4
    physics_ticks: int = 4
    use_pass_rates: bool = True
    persist_world: bool = False


@flax.struct.dataclass
class WorldState:
    """Full state of one world. `brain_carry` holds one carry per agent."""

    cells: Cells
    bodies: Bodies
    brain_carry: Any
    last_reward_delta: jax.Array
    tick: jax.Array
    step: jax.Array
    key: jax.Array


def _default_positions(cells: Cells, chem: Chemistry, count: int) -> np.ndarray:
    """Return `count` evenly spaced passable cells on the interior floor row."""
    passable = np.asarray(is_passable(cells.material, chem))
    shape = cells.material.shape
    floor_y = 1
    spots = [(x, floor_y, z) for x in range(1, shape[0] - 1) for z in range(1, shape[2] - 1) if passable[x, floor_y, z]]
    assert len(spots) >= count, f"floor row holds {len(spots)} passable cells, need {count}"
    if count == 1:
        picks = [len(spots) // 2]
    else:
        picks = np.rint(np.linspace(0, len(spots) - 1, count)).astype(int)
    return np.asarray([spots[i] for i in picks], dtype=np.int32)


def _initial_bodies(cells: Cells, chem: Chemistry, cfg: WorldConfig, spawn_pos) -> Bodies:
    """Build bodies at `spawn_pos`, or evenly spaced on the floor row."""
    count = int(cfg.max_agents)
    if spawn_pos is None:
        pos = _default_positions(cells, chem, count)
    else:
        pos = jnp.asarray(spawn_pos, dtype=jnp.int32)
        assert pos.shape == (count, 3), f"spawn_pos shape {pos.shape} is not ({count}, 3)"
    bodies = Bodies(
        pos=jnp.asarray(pos, jnp.int32),
        facing=jnp.zeros((count,), jnp.int32),
        energy=jnp.full((count,), cfg.body.initial_energy, jnp.float32),
        health=jnp.full((count,), cfg.body.max_health, jnp.float32),
        body_temp=jnp.full((count,), cfg.body.initial_temp, jnp.float32),
        grounded=jnp.zeros((count,), jnp.bool_),
        inv_mat=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_temp=jnp.zeros((count, cfg.body.inventory_size), jnp.bfloat16),
        inv_age=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_burn=jnp.zeros((count, cfg.body.inventory_size), jnp.uint8),
        inv_has=jnp.zeros((count, cfg.body.inventory_size), jnp.bool_),
        alive=jnp.ones((count,), jnp.bool_),
        signal=jnp.zeros((count, signal_width(cfg.body)), jnp.float32),
    )
    return bodies.replace(grounded=compute_grounded(bodies, cells, chem))


def init_world(
    config: WorldConfig, chem: Chemistry, brain, key: jax.Array, spawn_pos=None, cells: Cells | None = None
) -> WorldState:
    """Build a starting world: cells, bodies, brain carries, and counters at zero.

    Pass `cells` to start from a pre-built grid, or `spawn_pos` with
    shape `(max_agents, 3)` to place bodies at chosen cells. By
    default bodies stand evenly spaced on passable interior floor
    cells.
    """
    grid_cells = cells if cells is not None else initial_cells(config.grid, chem)
    bodies = _initial_bodies(grid_cells, chem, config, spawn_pos)
    count = int(config.max_agents)
    carry_key, state_key = jax.random.split(key, 2)
    carry_keys = jax.random.split(carry_key, count)
    brain_carry = jax.vmap(lambda k: brain.initialize_carry(k, None))(carry_keys)
    return WorldState(
        cells=grid_cells,
        bodies=bodies,
        brain_carry=brain_carry,
        last_reward_delta=jnp.zeros((count,), jnp.float32),
        tick=jnp.zeros((), jnp.int32),
        step=jnp.zeros((), jnp.int32),
        key=state_key,
    )


def reset_bodies(
    state: WorldState,
    config: WorldConfig,
    chem: Chemistry,
    brain,
    key: jax.Array,
    spawn_pos=None,
) -> WorldState:
    """Return the same cells and tick with fresh bodies and brain carries.

    Placed matter and the tick counter persist across lives; body
    energy, health, inventory, position, and carry reset. With
    `spawn_pos` given the result is pure under `jax.jit`.
    """
    bodies = _initial_bodies(state.cells, chem, config, spawn_pos)
    count = int(config.max_agents)
    carry_key, state_key = jax.random.split(key, 2)
    carry_keys = jax.random.split(carry_key, count)
    brain_carry = jax.vmap(lambda k: brain.initialize_carry(k, None))(carry_keys)
    return WorldState(
        cells=state.cells,
        bodies=bodies,
        brain_carry=brain_carry,
        last_reward_delta=jnp.zeros((count,), jnp.float32),
        tick=state.tick,
        step=jnp.zeros((), jnp.int32),
        key=state_key,
    )


def _metrics(bodies: Bodies, reward_delta: jax.Array, food_eaten: jax.Array, alive: jax.Array) -> dict:
    """Return per-step metrics with no Python control flow."""
    alive_count = bodies.alive.sum()
    denom = jnp.maximum(alive_count.astype(jnp.float32), jnp.float32(1.0))
    zero = jnp.float32(0.0)
    energy_mean = jnp.where(bodies.alive, bodies.energy, zero).sum() / denom
    health_mean = jnp.where(bodies.alive, bodies.health, zero).sum() / denom
    return {
        "alive_count": alive_count,
        "energy_mean": energy_mean,
        "health_mean": health_mean,
        "reward_delta": reward_delta,
        "food_eaten": food_eaten,
        "alive": alive,
    }


def _zero_metrics(count: int) -> dict:
    """Return zero metrics with the step metric shapes, for loop starts."""
    return {
        "alive_count": jnp.zeros((), jnp.int32),
        "energy_mean": jnp.zeros((), jnp.float32),
        "health_mean": jnp.zeros((), jnp.float32),
        "reward_delta": jnp.zeros((count,), jnp.float32),
        "food_eaten": jnp.zeros((count,), jnp.float32),
        "alive": jnp.zeros((count,), jnp.bool_),
    }


def step_world(
    state: WorldState, genomes, chem: Chemistry, brain, config: WorldConfig, rate_tick=None, static_rate_mod=None
) -> tuple[WorldState, dict]:
    """Run one agent step and return the new state and step metrics.

    The step senses, applies one brain per agent, resolves agent
    actions, runs `config.physics_ticks` physics ticks, then burial
    and body effects. Dead agents keep their carry, emit zero logits,
    and take no action. The `born` flag reads False on every step
    here, because this layer does not create bodies.
    """
    count = int(state.bodies.pos.shape[0])
    alive = state.bodies.alive
    next_key, act_key, phys_key = jax.random.split(state.key, 3)
    spatial, scalar, aim_feat = sense_all(state.cells, state.bodies, chem, config.body)
    obs = BrainObs(
        spatial=spatial,
        scalar=scalar,
        aim_features=aim_feat,
        reward_delta=state.last_reward_delta,
        born=jnp.zeros((count,), jnp.bool_),
    )
    actions_out, new_carry_raw = jax.vmap(brain.apply)(genomes, state.brain_carry, obs)
    logits = jnp.where(alive[:, None], actions_out.logits, jnp.zeros_like(actions_out.logits))

    def freeze(new, old):
        cond = alive.reshape((-1,) + (1,) * (new.ndim - 1))
        return jnp.where(cond, new, old)

    brain_carry = jax.tree.map(freeze, new_carry_raw, state.brain_carry)
    energy_before = state.bodies.energy
    health_before = state.bodies.health
    cells_1, bodies_1, expected_cost = apply_actions(state.cells, state.bodies, logits, chem, config.body, act_key)
    raw_eat = jnp.maximum(bodies_1.energy - energy_before + expected_cost, jnp.float32(0.0))
    food_eaten = jnp.where(bodies_1.health < health_before, jnp.float32(0.0), raw_eat)
    rates = DEFAULT_PASS_RATES if config.use_pass_rates else None
    cells_2 = run_ticks(
        cells_1,
        chem,
        phys_key,
        state.tick,
        config.physics_ticks,
        rates=rates,
        rate_tick=rate_tick,
        static_sched_mod=static_rate_mod,
    )
    bodies_2, crush_dmg = resolve_burial(bodies_1, cells_2, chem, config.body)
    bodies_3, reward_delta = apply_body_effects(
        bodies_2, cells_2, chem, config.body, energy_before, health_before, expected_cost, crush_dmg
    )
    new_state = WorldState(
        cells=cells_2,
        bodies=bodies_3,
        brain_carry=brain_carry,
        last_reward_delta=reward_delta,
        tick=state.tick + jnp.asarray(config.physics_ticks, jnp.int32),
        step=state.step + jnp.asarray(1, jnp.int32),
        key=next_key,
    )
    return new_state, _metrics(bodies_3, reward_delta, food_eaten, bodies_3.alive)


# Static schedule only for small super-steps: k=1 (S=8) traces 8 step copies
# (30.2 s, 2.23 GB) against 7.4 s on the runtime-cond path (agy 372 section 7).
MAX_STATIC_SUPER_STEPS = 2


def _static_step_fn(genomes, chem, brain, config, rate_start, ticks_per_step, period):
    """Return one static-schedule step function with a per-step barrier."""

    def static_step(carry: WorldState, sched, position_in_super: int):
        next_state, metrics = step_world(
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
    state, genomes, chem, brain, config, n_steps, count, super_steps, period, ticks_per_step, rate_start
):
    """Run a static step count on the static schedule, scanning whole super-steps."""
    rate_start_arr = jnp.asarray(rate_start, jnp.int32)
    ticks_arr = jnp.asarray(ticks_per_step, jnp.int32)
    static_step = _static_step_fn(genomes, chem, brain, config, rate_start, ticks_per_step, period)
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
    state, genomes, chem, brain, config, n_steps, count, super_steps, period, ticks_per_step, rate_start
):
    """Run a traced step count on the static schedule with two `fori_loop`s."""
    rate_start_arr = jnp.asarray(rate_start, jnp.int32)
    ticks_arr = jnp.asarray(ticks_per_step, jnp.int32)
    static_step = _static_step_fn(genomes, chem, brain, config, rate_start, ticks_per_step, period)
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
        return step_world(cur_state, genomes, chem, brain, config, rate_tick=sched)

    init = (state, _zero_metrics(count))
    after_blocks = jax.lax.fori_loop(jnp.zeros((), jnp.int32), whole_blocks_t, super_body, init)
    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), tail_steps_t, tail_body, after_blocks)


def _run_steps_fallback(state, genomes, chem, brain, config, n_steps, rate_start_tick, count):
    """Run steps with the plain scan or `fori_loop` and a traced schedule."""

    def scan_body(carry: WorldState, offset: jax.Array) -> tuple[WorldState, dict]:
        sched = (
            None if rate_start_tick is None else jnp.asarray(rate_start_tick, jnp.int32) + offset * config.physics_ticks
        )
        next_state, metrics = step_world(carry, genomes, chem, brain, config, rate_tick=sched)
        return next_state, metrics

    if isinstance(n_steps, int) and not isinstance(n_steps, bool):
        final_state, stacked = jax.lax.scan(scan_body, state, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)
        return final_state, stacked

    def fori_body(index: jax.Array, carry: tuple[WorldState, dict]) -> tuple[WorldState, dict]:
        sched = (
            None if rate_start_tick is None else jnp.asarray(rate_start_tick, jnp.int32) + index * config.physics_ticks
        )
        next_state, metrics = step_world(carry[0], genomes, chem, brain, config, rate_tick=sched)
        return next_state, metrics

    init = (state, _zero_metrics(count))
    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), jnp.asarray(n_steps, jnp.int32), fori_body, init)


def run_steps(
    state: WorldState, genomes, chem: Chemistry, brain, config: WorldConfig, n_steps, rate_start_tick=None
) -> tuple[WorldState, dict]:
    """Run `n_steps` agent steps and return the final state and metrics.

    A static Python int step count returns metrics stacked over steps; a traced count returns the
    metrics of the last step. With pass rates on, a Python-int `rate_start_tick`, and a super-step
    size `S = period // gcd(period, k)` at most `MAX_STATIC_SUPER_STEPS`, steps group into
    super-steps and each main-loop step forwards its residue as `static_rate_mod`, so no main-loop
    step emits a runtime `cond`; the traced tail (at most `S - 1` steps) uses the plain cond path.
    Larger `S` and all other cases keep the plain scan / `fori_loop` fallback. Results are identical
    on both paths (proven by the step-speed tests); the gate only bounds compile cost.
    """
    count = int(state.bodies.pos.shape[0])
    if config.use_pass_rates and isinstance(rate_start_tick, int) and not isinstance(rate_start_tick, bool):
        period = rate_cycle_period(DEFAULT_PASS_RATES)
        ticks_per_step = int(config.physics_ticks)
        super_steps = period // math.gcd(period, ticks_per_step)
        rate_start = int(rate_start_tick)
        if super_steps <= MAX_STATIC_SUPER_STEPS:
            if isinstance(n_steps, int) and not isinstance(n_steps, bool):
                return _run_steps_static_int(
                    state, genomes, chem, brain, config, n_steps, count, super_steps, period, ticks_per_step, rate_start
                )
            return _run_steps_static_traced(
                state, genomes, chem, brain, config, n_steps, count, super_steps, period, ticks_per_step, rate_start
            )
    return _run_steps_fallback(state, genomes, chem, brain, config, n_steps, rate_start_tick, count)
