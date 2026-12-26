"""One agent step: sense, apply brains, resolve actions, run physics, apply body effects (ADR 0012, layer 6)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from sim import native
from sim.chemistry import Chemistry
from sim.environment import supported
from sim.step import configured_passes, pass_rates_for_ticks, run_ticks

from ..agents import Bodies, apply_body_effects, resolve_burial
from ..agents.actions import apply_actions
from ..agents.bodies import learning_signal
from ..agents.senses import sense_all
from . import environment
from .brain_io import brain_actions, decode_actions, observations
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
    """Match the step metric shapes and the default integer width of the alive count."""
    return {
        "alive_count": jnp.zeros((), int),
        "energy_mean": jnp.zeros((), jnp.float32),
        "health_mean": jnp.zeros((), jnp.float32),
        "reward_delta": jnp.zeros((count,), jnp.float32),
        "food_eaten": jnp.zeros((count,), jnp.float32),
        "food_energy_gain": jnp.zeros((count,), jnp.float32),
        "alive": jnp.zeros((count,), jnp.bool_),
    }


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
    if not native.using_reference():
        # A viewer edit can split the step before physics. Apply Sim's input bounds once at that boundary.
        logits = jnp.where(jnp.isfinite(logits), jnp.clip(logits, -1, 1), 0)
    resolved = apply_actions(cells, bodies, logits, chem, body_cfg, act_key, record_events=record_events)
    _, acted, expected_cost = resolved[:3]
    raw_eat = jnp.maximum(acted.energy - bodies.energy + expected_cost, jnp.float32(0.0))
    food_eaten = jnp.where(acted.health < bodies.health, jnp.float32(0.0), raw_eat)
    return ActedStep(resolved, food_eaten, bodies.energy, bodies.health, physics_key, next_key)


def settle_step(bodies: Bodies, cells, chem: Chemistry, body_cfg, energy_before, health_before, expected_cost):
    """Apply burial and body effects after the physics; return `(bodies, reward_delta)`."""
    unburied, crush_dmg = resolve_burial(bodies, cells, chem, body_cfg)
    return apply_body_effects(unburied, cells, chem, body_cfg, energy_before, health_before, expected_cost, crush_dmg)


def _native(state, chem):
    return supported(state.cells, chem, state.key, state.bodies)


def observe_world(state, chem, config):
    """Read the same observation fields for every brain, without changing any part of the world."""
    if _native(state, chem):
        readings = environment.observe(state, chem, config.body)
    else:
        readings = sense_all(state.cells, state.bodies, chem, config.body)
    return observations(readings, state.last_reward_delta)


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
    snapshot=True,
) -> tuple[WorldState, jax.Array, tuple]:
    """Run one step and return the state, food eaten and requested action data.

    The default snapshot holds cells, bodies and expected costs before physics. Set `snapshot=False` to
    avoid a second grid copy. When requested, action events always come last.
    """
    passes = configured_passes(config.move_capacity, config.cuda_passes)
    acted = act_step(state.cells, state.bodies, logits, chem, config.body, state.key, record_events=record_events)
    cells_1, bodies_1, expected_cost = acted.resolved[:3]
    resolved = acted.resolved if snapshot else acted.resolved[3:]
    # Sparse movement needs the batch-wide overflow decision in the movement pass.
    if config.move_capacity is None and _native(state, chem):
        frame = environment.step(state, decode_actions(logits), chem, config, rate_tick, static_rate_mod)
        # Clipping and physics can erase the meal and action information needed by training.
        feedback = learning_signal(
            state.bodies.alive,
            frame.bodies.energy,
            frame.bodies.health,
            acted.energy_before,
            acted.health_before,
            expected_cost,
            config.body,
        )
        after = WorldState(brain_carry=brain_carry, last_reward_delta=feedback, **frame._asdict())
        return after, acted.food_eaten, resolved
    rates = pass_rates_for_ticks(config.physics_ticks) if config.use_pass_rates else None
    cells_2 = run_ticks(
        cells_1,
        chem,
        acted.physics_key,
        state.tick,
        config.physics_ticks,
        passes=passes,
        rates=rates,
        rate_tick=rate_tick,
        static_sched_mod=static_rate_mod,
    )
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
    return new_state, acted.food_eaten, resolved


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
    can_act=None,
    snapshot=True,
) -> tuple[WorldState, jax.Array, jax.Array, tuple]:
    """Resolve actions before physics; return `(state, food_eaten, logits, resolved actions)`.

    `can_act` is an optional `(A,)` mask. An agent outside it still senses and updates its brain, but does nothing.
    """
    obs = observe_world(state, chem, config)
    logits, brain_carry = brain_actions(
        brain, config.body, genomes, state.brain_carry, obs, state.bodies.alive, can_act
    )
    new_state, food_eaten, resolved = resolve_step(
        state,
        logits,
        brain_carry,
        chem,
        config,
        rate_tick,
        static_rate_mod,
        record_events=record_events,
        snapshot=snapshot,
    )
    return new_state, food_eaten, logits, resolved


@jax.custom_batching.custom_vmap
def _any_alive(alive):
    """Keep one scalar predicate across all worlds so vmap can skip an entire branch."""
    return jnp.any(alive)


@_any_alive.def_vmap
def _batch_any_alive(size, mapped, alive):
    return _any_alive(alive), False


def _idle_step(state, chem, config, rate_tick, static_rate_mod):
    """Advance physics with the zero actions and frozen memory of dead bodies."""
    count = state.bodies.pos.shape[0]
    actions = environment.Actions(
        jnp.zeros((count, 6), jnp.float32),
        jnp.zeros((count,), jnp.uint8),
        jnp.zeros_like(state.bodies.signal),
    )
    frame = environment.step(state, actions, chem, config, rate_tick, static_rate_mod)
    metrics = _zero_metrics(count)
    return state.replace(last_reward_delta=metrics["reward_delta"], **frame._asdict()), metrics


def _active_step(state, genomes, chem, brain, config, rate_tick=None, static_rate_mod=None, *, record_events=False):
    """Sense and act with the normal masks, including frozen memory for dead bodies."""
    new_state, food_eaten, _logits, resolved = advance_world(
        state, genomes, chem, brain, config, rate_tick, static_rate_mod, record_events=record_events, snapshot=False
    )
    metrics = _metrics(new_state.bodies, new_state.last_reward_delta, food_eaten, state.bodies)
    if record_events:
        metrics["action_events"] = resolved[-1]
    return new_state, metrics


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

    def active():
        return _active_step(
            state, genomes, chem, brain, config, rate_tick, static_rate_mod, record_events=record_events
        )

    # On CPU the branch changes float fusion in live steps and shifts feedback (test_growing_brain_event_replay).
    if jax.default_backend() != "gpu" or record_events or config.move_capacity is not None or not _native(state, chem):
        return active()
    return jax.lax.cond(
        _any_alive(state.bodies.alive), active, lambda: _idle_step(state, chem, config, rate_tick, static_rate_mod)
    )
