"""One agent step: sense, apply brains, resolve actions, run physics, apply body effects (ADR 0012, layer 6)."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...brains.io import BrainObs
from ..agents import Bodies, apply_body_effects, resolve_burial
from ..agents.actions import apply_actions
from ..agents.senses import sense_all
from ..chemistry import Chemistry
from ..step import movement_passes, pass_rates_for_ticks, run_rust_ticks, run_ticks
from .state import WorldConfig, WorldState


def food_energy_gain(before: Bodies, after: Bodies, food_eaten: jax.Array) -> jax.Array:
    """Credit only positive energy changes on safe meals, after step costs and clipping."""
    gain = jnp.maximum(after.energy - before.energy, jnp.float32(0.0))
    return jnp.where(before.alive & (food_eaten > 0), gain, jnp.float32(0.0))


def alive_means(bodies: Bodies) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the living count, and the mean energy and health of the living (0 when none live)."""
    alive_count = bodies.alive.sum()
    denom = jnp.maximum(alive_count.astype(jnp.float32), jnp.float32(1.0))
    zero = jnp.float32(0.0)
    energy_mean = jnp.where(bodies.alive, bodies.energy, zero).sum() / denom
    health_mean = jnp.where(bodies.alive, bodies.health, zero).sum() / denom
    return alive_count, energy_mean, health_mean


def _metrics(bodies: Bodies, reward_delta: jax.Array, food_eaten: jax.Array, before: Bodies) -> dict:
    """Return per-step metrics with no Python control flow."""
    alive_count, energy_mean, health_mean = alive_means(bodies)
    return {
        "alive_count": alive_count,
        "energy_mean": energy_mean,
        "health_mean": health_mean,
        "reward_delta": reward_delta,
        "food_eaten": food_eaten,
        "food_energy_gain": food_energy_gain(before, bodies, food_eaten),
        "alive": bodies.alive,
    }


def _zero_metrics(count: int) -> dict:
    """Return zero metrics with the step metric shapes, for loop starts."""
    return {
        "alive_count": jnp.zeros((), jnp.int32),
        "energy_mean": jnp.zeros((), jnp.float32),
        "health_mean": jnp.zeros((), jnp.float32),
        "reward_delta": jnp.zeros((count,), jnp.float32),
        "food_eaten": jnp.zeros((count,), jnp.float32),
        "food_energy_gain": jnp.zeros((count,), jnp.float32),
        "alive": jnp.zeros((count,), jnp.bool_),
    }


def _brain_actions(state, genomes, chem, brain, config, sense):
    alive = state.bodies.alive
    spatial, scalar, aim_feat = sense(state.cells, state.bodies, chem, config.body)
    obs = BrainObs(
        spatial=spatial,
        scalar=scalar,
        aim_features=aim_feat,
        reward_delta=state.last_reward_delta,
        born=jnp.zeros_like(alive),
    )
    actions_out, new_carry_raw = jax.vmap(brain.apply)(genomes, state.brain_carry, obs)
    logits = jnp.where(alive[:, None], actions_out.logits, jnp.zeros_like(actions_out.logits))

    def freeze(new, old):
        cond = alive.reshape((-1,) + (1,) * (new.ndim - 1))
        return jnp.where(cond, new, old)

    brain_carry = jax.tree.map(freeze, new_carry_raw, state.brain_carry)
    return logits, brain_carry


class ActedStep(NamedTuple):
    """One step after the actions and before the physics, with the values that `settle_step` compares against."""

    resolved: tuple
    food_eaten: jax.Array
    energy_before: jax.Array
    health_before: jax.Array
    physics_key: jax.Array
    next_key: jax.Array


def act_step(cells, bodies: Bodies, logits, chem: Chemistry, body_cfg, key, *, record_events=False) -> ActedStep:
    """Split the step key and resolve the actions. `resolved` holds what `apply_actions` returns."""
    next_key, act_key, physics_key = jax.random.split(key, 3)
    resolved = apply_actions(cells, bodies, logits, chem, body_cfg, act_key, record_events=record_events)
    _, acted, expected_cost = resolved[:3]
    raw_eat = jnp.maximum(acted.energy - bodies.energy + expected_cost, jnp.float32(0.0))
    food_eaten = jnp.where(acted.health < bodies.health, jnp.float32(0.0), raw_eat)
    return ActedStep(resolved, food_eaten, bodies.energy, bodies.health, physics_key, next_key)


def settle_step(bodies: Bodies, cells, chem: Chemistry, body_cfg, energy_before, health_before, expected_cost):
    """Apply burial and body effects after the physics; return `(bodies, reward_delta)`."""
    unburied, crush_dmg = resolve_burial(bodies, cells, chem, body_cfg)
    return apply_body_effects(unburied, cells, chem, body_cfg, energy_before, health_before, expected_cost, crush_dmg)


def _run_physics(cells, chem: Chemistry, config: WorldConfig, key, tick, rate_tick, static_rate_mod):
    """Run the physics ticks of one step with the engine that the config selects."""
    rates = pass_rates_for_ticks(config.physics_ticks) if config.use_pass_rates else None
    if config.rust_physics:
        return run_rust_ticks(cells, chem, key, tick, config.physics_ticks, rates=rates, rate_tick=rate_tick)
    return run_ticks(
        cells,
        chem,
        key,
        tick,
        config.physics_ticks,
        passes=movement_passes(config.move_capacity),
        rates=rates,
        rate_tick=rate_tick,
        static_sched_mod=static_rate_mod,
    )


def resolve_step(
    state: WorldState,
    logits: jax.Array,
    brain_carry,
    chem: Chemistry,
    config: WorldConfig,
    rate_tick=None,
    static_rate_mod=None,
    *,
    record_events=False,
) -> tuple[WorldState, jax.Array, tuple]:
    """Run one step from given logits; return `(state, food_eaten, resolved actions)`."""
    acted = act_step(state.cells, state.bodies, logits, chem, config.body, state.key, record_events=record_events)
    cells_1, bodies_1, expected_cost = acted.resolved[:3]
    cells_2 = _run_physics(cells_1, chem, config, acted.physics_key, state.tick, rate_tick, static_rate_mod)
    bodies_2, reward_delta = settle_step(
        bodies_1, cells_2, chem, config.body, acted.energy_before, acted.health_before, expected_cost
    )
    new_state = WorldState(
        cells=cells_2,
        bodies=bodies_2,
        brain_carry=brain_carry,
        last_reward_delta=reward_delta,
        tick=state.tick + jnp.asarray(config.physics_ticks, jnp.int32),
        step=state.step + jnp.asarray(1, jnp.int32),
        key=acted.next_key,
    )
    return new_state, acted.food_eaten, acted.resolved


def advance_world(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    rate_tick=None,
    static_rate_mod=None,
    *,
    record_events=False,
    sense=None,
) -> tuple[WorldState, jax.Array, jax.Array, tuple]:
    """Resolve actions before physics; return `(state, food_eaten, logits, resolved actions)`.

    `sense` replaces the observation encoder, so a caller can change what brains see and keep the world rules.
    """
    if sense is None:
        sense = partial(sense_all, rust=config.rust_physics)
    logits, brain_carry = _brain_actions(state, genomes, chem, brain, config, sense)
    new_state, food_eaten, resolved = resolve_step(
        state, logits, brain_carry, chem, config, rate_tick, static_rate_mod, record_events=record_events
    )
    return new_state, food_eaten, logits, resolved


def step_world(
    state: WorldState,
    genomes,
    chem: Chemistry,
    brain,
    config: WorldConfig,
    rate_tick=None,
    static_rate_mod=None,
    *,
    record_events=False,
) -> tuple[WorldState, dict]:
    """Run one agent step and return its metrics. Only event-aware callers receive action arrays."""
    new_state, food_eaten, _logits, resolved = advance_world(
        state, genomes, chem, brain, config, rate_tick, static_rate_mod, record_events=record_events
    )
    metrics = _metrics(new_state.bodies, new_state.last_reward_delta, food_eaten, state.bodies)
    if record_events:
        metrics["action_events"] = resolved[3]
    return new_state, metrics
