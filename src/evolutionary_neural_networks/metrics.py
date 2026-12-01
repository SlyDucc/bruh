"""Per-step population metrics, overall and for each brain type. Pure JAX, safe inside jit and loops.

Needs JaxLife patch 0003, which adds the per-agent arrays `eat_gain` and `died` to World.step's metrics.
Those arrays are in the agent order of the state *before* the step; JaxLife re-sorts agents during the step,
so per-type sums of them use the types from the state before the step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

TOTAL_KEYS = ("food_eaten", "food_per_agent", "births", "respawns", "deaths", "death_age")
TYPE_KEYS = ("count", "food_per_agent", "births", "deaths", "energy", "age")


def metric_keys(brain_types: tuple[str, ...]) -> tuple[str, ...]:
    """Names of the values step_metrics returns, in order: totals, then "<key>_<brain>" for each type."""
    return TOTAL_KEYS + tuple(f"{key}_{name}" for name in brain_types for key in TYPE_KEYS)


def brain_types_of(agent_states) -> jnp.ndarray:
    """The int brain type of each agent (MixedBrain genomes), or zeros for single-brain worlds."""
    genome = agent_states.genome_params
    if isinstance(genome, dict) and "type" in genome:
        return genome["type"]
    return jnp.zeros(agent_states.alive.shape, jnp.int32)


def _ratio(num, den):
    """num / den, or NaN when den is 0 (the caller skips NaN steps when it averages)."""
    return jnp.where(den > 0, num / jnp.maximum(den, 1), jnp.nan)


def step_metrics(prev, nxt, metrics: dict, num_types: int) -> jnp.ndarray:
    """Metrics for one World.step from `prev` to `nxt`, as a float32 vector in metric_keys() order."""
    a0, a1 = prev.agent_states, nxt.agent_states
    alive0 = a0.alive.astype(jnp.float32)
    alive1 = a1.alive.astype(jnp.float32)
    eat = metrics["eat_gain"].astype(jnp.float32)
    died = metrics["died"].astype(jnp.float32)
    # Agents of age 0 are children, or random agents that JaxLife adds after an extinction. Those
    # respawns appear only in a step with num_new_random > 0, so they are counted apart from births.
    respawned = metrics["num_new_random"] > 0
    newborn = alive1 * (a1.age == 0) * (1.0 - respawned)
    death_age = a0.age + 1.0  # act() adds AGE_SPEED (1) before an agent dies

    oh0 = jax.nn.one_hot(brain_types_of(a0), num_types)  # (agents, types), order before the step
    oh1 = jax.nn.one_hot(brain_types_of(a1), num_types)  # order after the step

    totals = [
        eat.sum(),
        _ratio(eat.sum(), alive0.sum()),
        newborn.sum(),
        jnp.asarray(metrics["num_new_random"], jnp.float32),
        died.sum(),
        _ratio((died * death_age).sum(), died.sum()),
    ]
    per_type = []
    for k in range(num_types):
        alive_k1 = alive1 * oh1[:, k]
        alive_k0 = alive0 * oh0[:, k]
        per_type += [
            alive_k1.sum(),
            _ratio((eat * oh0[:, k]).sum(), alive_k0.sum()),
            (newborn * oh1[:, k]).sum(),
            (died * oh0[:, k]).sum(),
            _ratio((a1.energy * alive_k1).sum(), alive_k1.sum()),
            _ratio((a1.age * alive_k1).sum(), alive_k1.sum()),
        ]
    return jnp.stack([jnp.asarray(v, jnp.float32) for v in totals + per_type])
