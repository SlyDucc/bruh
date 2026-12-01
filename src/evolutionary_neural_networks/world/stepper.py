"""Compiled world stepping, shared by the viewer and the trainer.

make_chunk runs n world steps in one compiled call (`jax.lax.fori_loop` with a runtime count, so a new n
does not recompile) and returns the mean of each metric over those steps.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks import metrics as step_metrics

# Per-step metrics from World.step that are logged (mean over each chunk), before this project's own metrics.
BASE_METRIC_KEYS = (
    "num_agents",
    "mean_energy",
    "average_age",
    "num_new_childs",
    "num_died",
    "main/kardashev_score_norm",
)


def metric_keys(brain_types: tuple[str, ...]) -> tuple[str, ...]:
    """Names of the values that a chunk returns, in order."""
    return BASE_METRIC_KEYS + step_metrics.metric_keys(tuple(brain_types))


def make_init(world):
    """A compiled `init(key)` that returns a fresh world with every leaf a strongly typed array.

    World.initialize leaves t as a Python int and some leaves weakly typed. After one step they become
    strongly typed arrays, so without this the compiled chunk would compile again on its second call
    and after every reset.
    """

    def init(key):
        world_state = world.initialize(key)
        world_state = world_state.replace(t=jnp.int32(world_state.t))
        return jax.tree.map(lambda x: jax.lax.convert_element_type(jnp.asarray(x), jnp.asarray(x).dtype), world_state)

    return jax.jit(init)


def make_chunk(world, brain_types: tuple[str, ...]):
    """A compiled `chunk(world_state, n)` -> (world_state, {metric: mean}). Pass n as a jnp.int32.

    The means skip NaN steps (for example food per agent when no agent of a type is alive); a metric with
    no finite step is NaN.
    """
    keys = metric_keys(brain_types)
    num_types = len(brain_types)

    def chunk(world_state, n):
        def body(_, carry):
            prev, sums, counts = carry
            world_state, metrics = world.step(prev, None)
            base = jnp.stack([jnp.asarray(metrics[k], jnp.float32) for k in BASE_METRIC_KEYS])
            vals = jnp.concatenate([base, step_metrics.step_metrics(prev, world_state, metrics, num_types)])
            ok = jnp.isfinite(vals)
            return world_state, sums + jnp.where(ok, vals, 0.0), counts + ok

        zeros = jnp.zeros(len(keys), jnp.float32)
        world_state, sums, counts = jax.lax.fori_loop(0, n, body, (world_state, zeros, zeros))
        means = jnp.where(counts > 0, sums / jnp.maximum(counts, 1.0), jnp.nan)
        return world_state, {k: means[i] for i, k in enumerate(keys)}

    return jax.jit(chunk)
