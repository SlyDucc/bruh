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
from ..step import movement_passes, pass_rates_for_ticks, run_ticks
from .native_step import native_step
from .state import WorldConfig, WorldState


class Acted(NamedTuple):
    """What the actions of one step did, before its physics."""

    food_eaten: jax.Array
    health: jax.Array
    # The arrays of `apply_actions`, or `None` when the caller did not ask for events.
    events: tuple | None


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


def step_metrics(state: WorldState, acted: Acted, before: WorldState) -> dict:
    """Return the metrics of the step from `before` to `state`."""
    bodies = state.bodies
    alive_count, energy_mean, health_mean = alive_means(bodies)
    return {
        "alive_count": alive_count,
        "energy_mean": energy_mean,
        "health_mean": health_mean,
        "reward_delta": state.last_reward_delta,
        "food_eaten": acted.food_eaten,
        "food_energy_gain": food_energy_gain(before.bodies, bodies, acted.food_eaten),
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


def think(brain, genomes, brain_carry, view: tuple, reward_delta: jax.Array, alive: jax.Array):
    """Return `(logits, next carry)` of all agents of one world from the `(spatial, scalar, aim)` arrays of the senses.

    Dead agents get zero logits and keep their carry.
    """
    spatial, scalar, aim_features = view
    obs = BrainObs(
        spatial=spatial,
        scalar=scalar,
        aim_features=aim_features,
        reward_delta=reward_delta,
        born=jnp.zeros_like(alive),
    )
    actions, new_carry = jax.vmap(brain.apply)(genomes, brain_carry, obs)
    logits = jnp.where(alive[:, None], actions.logits, jnp.zeros_like(actions.logits))

    def freeze(new, old):
        cond = alive.reshape((-1,) + (1,) * (new.ndim - 1))
        return jnp.where(cond, new, old)

    return logits, jax.tree.map(freeze, new_carry, brain_carry)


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


def _resolve_jax(state, logits, chem: Chemistry, config: WorldConfig, rates, rate_tick, static_rate_mod, record_events):
    """Return `(cells, bodies, reward_delta, next key, Acted)` after one step."""
    step = act_step(state.cells, state.bodies, logits, chem, config.body, state.key, record_events=record_events)
    cells, bodies, expected_cost, *events = step.resolved
    cells = run_ticks(
        cells,
        chem,
        step.physics_key,
        state.tick,
        config.physics_ticks,
        passes=movement_passes(config.move_capacity),
        rates=rates,
        rate_tick=rate_tick,
        static_sched_mod=static_rate_mod,
    )
    acted = Acted(step.food_eaten, bodies.health, events[0] if events else None)
    bodies, reward = settle_step(
        bodies, cells, chem, config.body, step.energy_before, step.health_before, expected_cost
    )
    return cells, bodies, reward, step.next_key, acted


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
) -> tuple[WorldState, Acted]:
    """Run one step from given logits, with the engine that the config selects."""
    rates = pass_rates_for_ticks(config.physics_ticks) if config.use_pass_rates else None
    if config.rust_physics:
        result = native_step(state, logits, chem, config, rates, rate_tick)
        *result, food_eaten, health, events = result
        acted = Acted(food_eaten, health, events if record_events else None)
    else:
        *result, acted = _resolve_jax(state, logits, chem, config, rates, rate_tick, static_rate_mod, record_events)
    cells, bodies, reward_delta, next_key = result
    new_state = WorldState(
        cells=cells,
        bodies=bodies,
        brain_carry=brain_carry,
        last_reward_delta=reward_delta,
        tick=state.tick + jnp.asarray(config.physics_ticks, jnp.int32),
        step=state.step + jnp.asarray(1, jnp.int32),
        key=next_key,
    )
    return new_state, acted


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
    can_act=None,
) -> tuple[WorldState, jax.Array, Acted]:
    """Resolve actions before physics; return `(state, logits, what the actions did)`.

    `sense` replaces the observation encoder, so a caller can change what brains see and keep the world rules.
    `can_act` is an optional `(A,)` mask. An agent outside it still senses and updates its brain, but does nothing.
    """
    if sense is None:
        sense = partial(sense_all, rust=config.rust_physics)
    view = sense(state.cells, state.bodies, chem, config.body)
    logits, brain_carry = think(brain, genomes, state.brain_carry, view, state.last_reward_delta, state.bodies.alive)
    if can_act is not None:
        logits = jnp.where(can_act[:, None], logits, jnp.zeros_like(logits))
    new_state, acted = resolve_step(
        state, logits, brain_carry, chem, config, rate_tick, static_rate_mod, record_events=record_events
    )
    return new_state, logits, acted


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
    new_state, _logits, acted = advance_world(
        state, genomes, chem, brain, config, rate_tick, static_rate_mod, record_events=record_events
    )
    metrics = step_metrics(new_state, acted, state)
    if record_events:
        metrics["action_events"] = acted.events
    return new_state, metrics
