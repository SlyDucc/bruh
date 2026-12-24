"""A reward memory: one plastic vector that learns in life which kinds of cell bring a gain or a loss.

It is a fast weight layer with the error-correcting update of Schlag and others (2021,
https://arxiv.org/abs/2102.11174). The update uses only signals that are present at the synapse.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

KEY_SIZE = 8  # numbers that describe one cell
WRITE_START = 0.2  # |M(t)| at which a fresh genome stores half of an outcome; about 1.6 energy
RATE_START = 2.0  # logit of the share of the error that one strong outcome corrects: 0.88


def init_memory(key, channels: int) -> dict:
    return {
        "w_cue": jax.random.normal(key, (KEY_SIZE, channels + 1)),
        "memory0": jnp.zeros((KEY_SIZE,), jnp.float32),
        "logit_rate": jnp.asarray(RATE_START, jnp.float32),
        "log_write": jnp.asarray(math.log(WRITE_START), jnp.float32),
    }


def memory_state() -> dict:
    return {"memory": jnp.zeros((KEY_SIZE,), jnp.float32), "cue": jnp.zeros((KEY_SIZE,), jnp.float32)}


def update_memory(genome: dict, carry: dict, aim, m, started, writes):
    """Credit `m` to the cell that was in front one step ago, then predict `m` for the cell in front now.

    `writes` is 1, or 0 to keep the inherited memory. Returns `(prediction, state)`.
    """
    memory = jnp.where(started, carry["memory"], genome["memory0"])
    # Living costs a little energy on every step. The write strength keeps that from erasing real outcomes.
    threshold_sq = jnp.exp(2.0 * jnp.clip(genome["log_write"], -15.0, 15.0))
    strength = m**2 / (m**2 + threshold_sq)
    error = m - memory @ carry["cue"]
    memory = memory + writes * jax.nn.sigmoid(genome["logit_rate"]) * strength * error * carry["cue"]
    # The constant input lets evolution center the colors, which are never negative.
    cue = jnp.tanh(genome["w_cue"] @ jnp.append(aim, 1.0) / math.sqrt(aim.size + 1))
    # With length 1, an update can never overshoot.
    cue = cue / jnp.sqrt(jnp.maximum(cue @ cue, 1e-6))
    return memory @ cue, {"memory": memory, "cue": cue}
