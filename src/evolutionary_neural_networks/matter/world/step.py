"""One agent step: sense, apply brains, resolve actions, run physics, apply body effects (ADR 0012, layer 6)."""

import jax
import jax.numpy as jnp

from ...brains.io import BrainObs
from ..agents import Bodies, apply_body_effects, resolve_burial
from ..agents.actions import apply_actions
from ..agents.senses import sense_all
from ..chemistry import Chemistry
from ..step import movement_passes, pass_rates_for_ticks, run_ticks
from .state import WorldConfig, WorldState


def food_energy_gain(before: Bodies, after: Bodies, food_eaten: jax.Array) -> jax.Array:
    """Credit only positive energy changes on safe meals, after step costs and clipping."""
    gain = jnp.maximum(after.energy - before.energy, jnp.float32(0.0))
    return jnp.where(before.alive & (food_eaten > 0), gain, jnp.float32(0.0))


def _metrics(bodies: Bodies, reward_delta: jax.Array, food_eaten: jax.Array, before: Bodies) -> dict:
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
    """Mask dead agents and freeze their carries."""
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
    sense=sense_all,
) -> tuple[WorldState, jax.Array, jax.Array, tuple]:
    """Resolve actions before physics; return `(state, food_eaten, logits, resolved actions)`.

    `sense` replaces the observation encoder, so a caller can change what brains see and keep the world rules.
    """
    next_key, act_key, phys_key = jax.random.split(state.key, 3)
    logits, brain_carry = _brain_actions(state, genomes, chem, brain, config, sense)
    energy_before, health_before = state.bodies.energy, state.bodies.health
    resolved = apply_actions(state.cells, state.bodies, logits, chem, config.body, act_key, record_events=record_events)
    cells_1, bodies_1, expected_cost = resolved[:3]
    raw_eat = jnp.maximum(bodies_1.energy - energy_before + expected_cost, jnp.float32(0.0))
    food_eaten = jnp.where(bodies_1.health < health_before, jnp.float32(0.0), raw_eat)
    rates = pass_rates_for_ticks(config.physics_ticks) if config.use_pass_rates else None
    cells_2 = run_ticks(
        cells_1,
        chem,
        phys_key,
        state.tick,
        config.physics_ticks,
        passes=movement_passes(config.move_capacity),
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
