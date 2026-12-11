"""Agent step and rollout for the material world (ADR 0012, slice 7).

This module is layer 6. It joins matter layers 1 to 5 with the brain
adapter in `brains/io.py`. One agent step senses, applies the brains,
resolves agent actions, runs `physics_ticks` physics ticks, resolves
burial and body effects, and reports metrics. A static step count runs
as a scan with `unroll=1`, so compile time stays flat in the step
count. A traced step count runs as a `fori_loop`. This module names
no material.
"""

from dataclasses import dataclass, field
from typing import Any

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np

from ..brains.io import BrainObs
from .actions import apply_actions
from .bodies import Bodies, BodyConfig, apply_body_effects, compute_grounded, is_passable, resolve_burial, signal_width
from .cells import Cells, Config, initial_cells
from .chemistry import Chemistry
from .senses import sense_all
from .step import DEFAULT_PASS_RATES, run_ticks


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
    state: WorldState, genomes, chem: Chemistry, brain, config: WorldConfig, rate_tick=None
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
    cells_2 = run_ticks(cells_1, chem, phys_key, state.tick, config.physics_ticks, rates=rates, rate_tick=rate_tick)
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


def run_steps(
    state: WorldState, genomes, chem: Chemistry, brain, config: WorldConfig, n_steps, rate_start_tick=None
) -> tuple[WorldState, dict]:
    """Run `n_steps` agent steps and return the final state and metrics.

    A static Python int step count runs as a scan with `unroll=1` and
    returns metrics stacked over steps. A traced step count runs as
    a `fori_loop` and returns the metrics of the last step.
    """
    count = int(state.bodies.pos.shape[0])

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
