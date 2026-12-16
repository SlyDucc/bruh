"""Apply passive sounds and active vocal signals during agent actions."""

import jax
import jax.numpy as jnp

from ..cells import Cells


def _add_sound(
    cells: Cells, x: jax.Array, y: jax.Array, z: jax.Array, amount: jax.Array, cond: jax.Array, *, active=None
) -> Cells:
    """Add a coarse sound value at a cell when `cond` holds."""
    cx = jnp.clip(x // 2, 0, cells.sound.shape[0] - 1)
    cy = jnp.clip(y // 2, 0, cells.sound.shape[1] - 1)
    cz = jnp.clip(z // 2, 0, cells.sound.shape[2] - 1)
    if active is not None:
        cx = jnp.where(active, cx, cells.sound.shape[0])
    add = jnp.where(cond, jnp.asarray(amount, jnp.bfloat16), jnp.zeros((), jnp.bfloat16))
    return cells.replace(sound=cells.sound.at[cx, cy, cz].add(add, mode="drop"))


def _apply_signal(cells, bodies, cfg, i, x, y, z, logits_i, alive_i, *, active=None):
    """Emit one vocal signal for body `i` (logit 6 legacy path, or vocal channels past the 0.2 deadband)."""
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
        cost = jnp.float32(cfg.signal_cost) * jnp.abs(stored).sum(axis=-1)
        return cells, bodies, cost.astype(jnp.float32)
    signal = logits_i[..., 6]
    cond = alive_i & jnp.bool_(cfg.allow_signal) & (jnp.abs(signal) > 0.2)
    cells = _add_sound(cells, x, y, z, jnp.abs(signal) * jnp.float32(cfg.signal_amp), cond, active=active)
    cost = jnp.where(cond, jnp.float32(cfg.signal_cost) * jnp.abs(signal), jnp.float32(0.0))
    bodies = bodies.replace(signal=bodies.signal.at[i].set(jnp.zeros_like(bodies.signal[i])))
    return cells, bodies, cost
