"""Apply passive sounds and active vocal signals during agent actions."""

import jax
import jax.numpy as jnp

from sim import native
from sim.cells import Cells


def _add_sound(
    cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array, amount: jax.Array, cond: jax.Array, *, active=None
) -> Cells:
    cx = jnp.clip(x // 2, 0, cells.sound.shape[0] - 1)
    cy = jnp.clip(y // 2, 0, cells.sound.shape[1] - 1)
    cz = jnp.clip(z // 2, 0, cells.sound.shape[2] - 1)
    if active is not None:
        cx = jnp.where(active, cx, cells.sound.shape[0])
    add = jnp.where(cond, jnp.asarray(amount, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
    return cells.replace(sound=cells.sound.at[cx, cy, cz].add(add, mode="drop"))


def _apply_signal(cells, bodies, cfg, i, x, y, z, logits_i, alive_i, *, prior_cost=0.0, active=None):
    """Emit a signal and add its energy cost to the other actions."""
    channels = int(cfg.signal_channels)
    if channels >= 1:
        vocal = jnp.concatenate([logits_i[..., 6:7], logits_i[..., 13 : 13 + channels - 1]], axis=-1).astype(
            jnp.float32
        )
        live = alive_i[..., None] & jnp.bool_(cfg.allow_signal) & (jnp.abs(vocal) > 0.2)
        stored = jnp.where(live, vocal, jnp.zeros_like(vocal))
        if active is not None:
            stored = jnp.where(active[:, None], stored, bodies.signal)
        bodies = bodies.replace(signal=bodies.signal.at[i].set(stored))
        rate = jnp.float32(cfg.signal_cost)
        strength = jnp.abs(stored).sum(axis=-1)
        # The native call can split XLA's fused multiply-add. Match the original CPU
        # rounding for reductions and masked actions (test_vocal_cost_matches_replay).
        if (
            (channels > 1 or active is not None)
            and not native.using_reference()
            and jax.default_backend() == "cpu"
            and not jax.config.jax_disable_jit
            and native._cpu_fuses_multiply_add()
        ):
            return cells, bodies, jax.lax.fma(rate, strength, jnp.float32(prior_cost))
        return cells, bodies, prior_cost + rate * strength
    signal = logits_i[..., 6]
    cond = alive_i & jnp.bool_(cfg.allow_signal) & (jnp.abs(signal) > 0.2)
    cells = _add_sound(cells, x, y, z, jnp.abs(signal) * jnp.float32(cfg.signal_amp), cond, active=active)
    cost = jnp.where(cond, jnp.float32(cfg.signal_cost) * jnp.abs(signal), jnp.float32(0.0))
    bodies = bodies.replace(signal=bodies.signal.at[i].set(jnp.zeros_like(bodies.signal[i])))
    return cells, bodies, prior_cost + cost
