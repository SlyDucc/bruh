"""Hit-gated scene-contrast retina and plastic softmax WTA salience attention bottleneck."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.plasticity import W_MAX

CONTRAST_CHANNELS = 5  # Leading material channels (RGB, state, mass) used for scene contrast.
_FAR_SLOTS = 27
_NEAR_SLOTS = 27
_STATE_CH = 3
_TEMP_CH = 5
_HIT_PROX_CH = 7
_PRESENCE_CH = 9
_NEAR_SELF_SLOT = 13  # Center (0, 0, 0) body cell in the 3x3x3 near patch.
_NEAR_NON_SELF = jnp.ones((_NEAR_SLOTS,), dtype=jnp.bool_).at[_NEAR_SELF_SLOT].set(False)

# Normalized generic 2D (3 x 9) far-field and 3D (3 x 3 x 3) near-field sensor coordinates.
_FAR_COORDS = jnp.asarray(
    [[(col - 4.0) / 4.0, row - 1.0] for row in range(3) for col in range(9)],
    dtype=jnp.float32,
)
_NEAR_COORDS = jnp.asarray(
    [[(idx // 9) - 1.0, ((idx // 3) % 3) - 1.0, (idx % 3) - 1.0] for idx in range(_NEAR_SLOTS)],
    dtype=jnp.float32,
)


def salience_input_dim(k_far: int, k_near: int, c_ret: int, n_scalar: int) -> int:
    """Return the controller input width produced by the salience attention bottleneck."""
    return k_far * (4 + c_ret) + k_near * (4 + c_ret) + c_ret + n_scalar


def salience_ret_shape(c_cell: int, c_ret: int) -> tuple[int, int]:
    """Return retinal matrix shape `(c_cell + CONTRAST_CHANNELS, c_ret)` for contrast-augmented cells."""
    return (c_cell + CONTRAST_CHANNELS, c_ret)


def init_salience_carry(k_far: int, c_ret: int) -> dict[str, jax.Array]:
    """Return newborn carry tensors for plastic far-field salience queries."""
    return {
        "sal_q_far": jnp.zeros((c_ret, k_far), jnp.float32),
        "sal_eq_far": jnp.zeros((c_ret, k_far), jnp.float32),
    }


def init_salience_params(rng: jax.Array, k_far: int, k_near: int, c_ret: int) -> dict[str, jax.Array]:
    """Return initial evolved salience-attention genes (queries, biases, and softmax temperatures)."""
    k_qf, k_qn = jax.random.split(jax.random.fold_in(rng, 202), 2)
    params: dict[str, jax.Array] = {"sal_ret_b0": jnp.zeros((c_ret,), jnp.float32)}
    if k_far > 0:
        params.update(
            {
                "sal_q_far0": 0.5 * jax.random.normal(k_qf, (c_ret, k_far), jnp.float32),
                "sal_b_far": jnp.zeros((k_far,), jnp.float32),
                "sal_log_temp_far": jnp.full((k_far,), math.log(2.0), jnp.float32),
            }
        )
    if k_near > 0:
        params.update(
            {
                "sal_q_near0": 0.5 * jax.random.normal(k_qn, (c_ret, k_near), jnp.float32),
                "sal_b_near": jnp.zeros((k_near,), jnp.float32),
                "sal_log_temp_near": jnp.full((k_near,), math.log(2.0), jnp.float32),
            }
        )
    return params


def _far_summary(
    far_enc: jax.Array,
    far_raw: jax.Array,
    far_hit: jax.Array,
    q_far: jax.Array,
    b_far: jax.Array,
    log_temp_far: jax.Array,
) -> jax.Array:
    """Compute softmax WTA attended `(yaw, pitch, proximity, hit_mass, features)` over far slots."""
    k_far = q_far.shape[1]
    temp = jnp.clip(jnp.exp(log_temp_far), 0.2, 12.0)
    logits = temp[None, :] * (far_enc @ q_far + b_far[None, :])
    logits = jnp.where(far_hit[:, None] > 0.5, logits, jnp.float32(-1e4))
    logits_ext = jnp.concatenate([logits, jnp.zeros((1, k_far), jnp.float32)], axis=0)
    attn = jax.nn.softmax(logits_ext, axis=0)[:_FAR_SLOTS, :]
    mass = jnp.sum(attn, axis=0)
    coords = attn.T @ _FAR_COORDS
    prox = attn.T @ far_raw[:, _HIT_PROX_CH]
    what = attn.T @ far_enc
    return jnp.concatenate([coords, prox[:, None], mass[:, None], what], axis=-1).reshape(-1)


def _near_hit_mask(near_raw: jax.Array) -> jax.Array:
    """Return float mask of visible non-empty near cells (matter, hot gas, or other bodies; never own body)."""
    has_signal = jnp.sum(jnp.abs(near_raw[:, :CONTRAST_CHANNELS]), axis=-1) > 1e-6
    non_gas = near_raw[:, _STATE_CH] < 0.9
    hot_gas = near_raw[:, _TEMP_CH] > 0.25
    other_body = near_raw[:, _PRESENCE_CH] > 0.5
    return (_NEAR_NON_SELF & ((has_signal & (non_gas | hot_gas)) | other_body)).astype(jnp.float32)


def _near_summary(
    near_enc: jax.Array,
    q_near: jax.Array,
    b_near: jax.Array,
    log_temp_near: jax.Array,
    hit_mask: jax.Array | None = None,
) -> jax.Array:
    """Compute softmax WTA attended `(dx, dy, dz, hit_mass, features)` over the 3x3x3 near patch."""
    k_near = q_near.shape[1]
    temp = jnp.clip(jnp.exp(log_temp_near), 0.2, 12.0)
    logits = temp[None, :] * (near_enc @ q_near + b_near[None, :])
    if hit_mask is not None:
        logits = jnp.where(hit_mask[:, None] > 0.5, logits, jnp.float32(-1e4))
    logits_ext = jnp.concatenate([logits, jnp.zeros((1, k_near), jnp.float32)], axis=0)
    attn = jax.nn.softmax(logits_ext, axis=0)[:_NEAR_SLOTS, :]
    mass = jnp.sum(attn, axis=0)
    coords = attn.T @ _NEAR_COORDS
    what = attn.T @ near_enc
    return jnp.concatenate([coords, mass[:, None], what], axis=-1).reshape(-1)


def _encode_field(
    raw: jax.Array,
    ret_w: jax.Array,
    ret_b: jax.Array,
    hit_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return `(encoded, mean)` for a 27-slot field using scene-contrast retinal features."""
    if hit_mask is not None:
        mean = jnp.sum(raw[:, :CONTRAST_CHANNELS] * hit_mask[:, None], axis=0) / jnp.maximum(jnp.sum(hit_mask), 1.0)
        contrast = (raw[:, :CONTRAST_CHANNELS] - mean[None, :]) * hit_mask[:, None]
        enc = jnp.tanh(jnp.concatenate([raw, contrast], axis=-1) @ ret_w + ret_b[None, :]) * hit_mask[:, None]
        return enc, mean
    mean = jnp.mean(raw[:, :CONTRAST_CHANNELS], axis=0)
    feat = jnp.concatenate([raw, raw[:, :CONTRAST_CHANNELS] - mean[None, :]], axis=-1)
    return jnp.tanh(feat @ ret_w + ret_b[None, :]), mean


def update_salience_attention(brain, genome: dict, carry: dict, obs, started, m) -> dict:
    """Run scene-contrast hit-gated retinal encoding, plastic WTA attention, and trace updates."""
    ret_w0 = jnp.clip(genome["ret_w0"], -W_MAX, W_MAX)
    ret_w_prev = jnp.where(started, carry["ret_w"], ret_w0)
    ret_eta = jnp.clip(jnp.exp(genome["ret_log_eta"]), 0.0, 0.5)
    ret_decay = jnp.clip(jnp.exp(genome["ret_log_decay"]), 0.0, 1.0)
    ret_trace = jax.nn.sigmoid(genome["ret_logit_trace"])
    # Decay relaxes lifetime retinal deltas back toward the evolved prior `ret_w0` rather than erasing vision to 0.
    ret_w = jnp.clip(ret_w_prev + ret_decay * (ret_w0 - ret_w_prev) + ret_eta * m * carry["ret_e"], -W_MAX, W_MAX)

    near_raw = obs.spatial[:_NEAR_SLOTS]
    far_raw = obs.spatial[_NEAR_SLOTS:]
    ret_b = genome["sal_ret_b0"]
    far_hit = (far_raw[:, _HIT_PROX_CH] > 0.0).astype(jnp.float32)
    near_hit = _near_hit_mask(near_raw)
    far_enc, _ = _encode_field(far_raw, ret_w, ret_b, far_hit if brain.sal_far_rays else None)
    near_enc, near_mean = _encode_field(near_raw, ret_w, ret_b, near_hit)
    aim_feat = jnp.concatenate([obs.aim_features, obs.aim_features[:CONTRAST_CHANNELS] - near_mean])
    aim_enc = jnp.tanh(aim_feat @ ret_w + ret_b)
    ret_e = (
        ret_trace * carry["ret_e"]
        + genome["ret_a"] * jnp.outer(aim_feat, aim_enc)
        + genome["ret_b"] * aim_feat[:, None]
    )

    parts: list[jax.Array] = []
    sal_q_far = None
    sal_eq_far = None
    if brain.sal_k_far > 0:
        q0 = jnp.clip(genome["sal_q_far0"], -W_MAX, W_MAX)
        q_prev = jnp.where(started, carry["sal_q_far"], q0)
        sal_q_far = jnp.clip(q_prev + ret_decay * (q0 - q_prev) + ret_eta * m * carry["sal_eq_far"], -W_MAX, W_MAX)
        aim_sal = aim_enc @ sal_q_far + genome["sal_b_far"]
        sal_eq_far = (
            ret_trace * carry["sal_eq_far"]
            + genome["ret_a"] * jnp.outer(aim_enc, jnp.tanh(aim_sal))
            + genome["ret_b"] * aim_enc[:, None]
        )
        if brain.sal_far_rays:
            parts.append(
                _far_summary(far_enc, far_raw, far_hit, sal_q_far, genome["sal_b_far"], genome["sal_log_temp_far"])
            )
        else:
            parts.append(_near_summary(far_enc, sal_q_far, genome["sal_b_far"], genome["sal_log_temp_far"]))
    if brain.sal_k_near > 0:
        parts.append(
            _near_summary(
                near_enc, genome["sal_q_near0"], genome["sal_b_near"], genome["sal_log_temp_near"], hit_mask=near_hit
            )
        )
    parts.extend([aim_enc, obs.scalar])
    return {
        "x": jnp.concatenate(parts),
        "ret_w": ret_w,
        "ret_e": ret_e,
        "sal_q_far": sal_q_far,
        "sal_eq_far": sal_eq_far,
    }
