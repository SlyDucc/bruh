"""Hit-gated scene-contrast retina and plastic softmax WTA salience attention bottleneck."""

from __future__ import annotations

import math
from functools import cache

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.plasticity import W_MAX, sigmoid

CONTRAST_CHANNELS = 5  # Leading material channels (RGB, state, mass) used for scene contrast.
_FAR_SLOTS = 27
_NEAR_SLOTS = 27
_STATE_CH = 3
_TEMP_CH = 5
_HIT_PROX_CH = 7
_PRESENCE_CH = 9
_NEAR_SELF_SLOT = 13  # Center (0, 0, 0) body cell in the 3x3x3 near patch.


def _make_coordinates(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalized positions in the 3 × 9 far field and the 3 × 3 × 3 near field."""
    slot = torch.arange(_NEAR_SLOTS, device=device)
    far = torch.stack(((slot % 9 - 4) * 0.25, slot // 9 - 1), dim=-1).float()
    near = torch.stack((slot // 9, slot // 3 % 3, slot % 3), dim=-1).float() - 1
    return far, near, slot != _NEAR_SELF_SLOT


_cached_coordinates = cache(_make_coordinates)


def _coordinates(device):
    # Keep the Python device cache out of the compiled policy.
    return _make_coordinates(device) if torch.compiler.is_compiling() else _cached_coordinates(device)


def salience_input_dim(k_far: int, k_near: int, c_ret: int, n_scalar: int) -> int:
    """Return the controller input width produced by the salience attention bottleneck."""
    return k_far * (4 + c_ret) + k_near * (4 + c_ret) + c_ret + n_scalar


def salience_ret_shape(c_cell: int, c_ret: int) -> tuple[int, int]:
    """Return retinal matrix shape `(c_cell + CONTRAST_CHANNELS, c_ret)` for contrast-augmented cells."""
    return (c_cell + CONTRAST_CHANNELS, c_ret)


def init_salience_carry(k_far: int, c_ret: int, *, device=None) -> dict[str, torch.Tensor]:
    """Return newborn carry tensors for plastic far-field salience queries."""
    return {
        "sal_q_far": torch.zeros((c_ret, k_far), dtype=torch.float32, device=device),
        "sal_eq_far": torch.zeros((c_ret, k_far), dtype=torch.float32, device=device),
    }


def init_salience_params(rng: torch.Tensor, k_far: int, k_near: int, c_ret: int) -> dict[str, torch.Tensor]:
    """Return initial evolved salience-attention genes (queries, biases, and softmax temperatures)."""
    k_qf, k_qn = randomness.split(randomness.fold_in(rng, 202), 2)
    params: dict[str, torch.Tensor] = {"sal_ret_b0": rng.new_zeros((c_ret,), dtype=torch.float32)}
    if k_far > 0:
        params.update(
            {
                "sal_q_far0": 0.5 * randomness.normal(k_qf, (c_ret, k_far), dtype=torch.float32),
                "sal_b_far": rng.new_zeros((k_far,), dtype=torch.float32),
                "sal_log_temp_far": rng.new_full((k_far,), math.log(2.0), dtype=torch.float32),
            }
        )
    if k_near > 0:
        params.update(
            {
                "sal_q_near0": 0.5 * randomness.normal(k_qn, (c_ret, k_near), dtype=torch.float32),
                "sal_b_near": rng.new_zeros((k_near,), dtype=torch.float32),
                "sal_log_temp_near": rng.new_full((k_near,), math.log(2.0), dtype=torch.float32),
            }
        )
    return params


def _far_summary(
    far_enc: torch.Tensor,
    far_raw: torch.Tensor,
    far_hit: torch.Tensor,
    q_far: torch.Tensor,
    b_far: torch.Tensor,
    log_temp_far: torch.Tensor,
) -> torch.Tensor:
    """Compute softmax WTA attended `(yaw, pitch, proximity, hit_mass, features)` over far slots."""
    k_far = q_far.shape[1]
    temp = torch.clamp(torch.exp(log_temp_far), 0.2, 12.0)
    logits = temp[None, :] * (far_enc @ q_far + b_far[None, :])
    logits = torch.where(far_hit[:, None] > 0.5, logits, -1e4)
    logits_ext = torch.cat([logits, logits.new_zeros((1, k_far))], dim=0)
    attn = torch.softmax(logits_ext, dim=0)[:_FAR_SLOTS, :]
    mass = torch.sum(attn, dim=0)
    far, _, _ = _coordinates(far_raw.device)
    coords = attn.T @ far
    prox = attn.T @ far_raw[:, _HIT_PROX_CH]
    what = attn.T @ far_enc
    return torch.cat([coords, prox[:, None], mass[:, None], what], dim=-1).reshape(-1)


def _near_hit_mask(near_raw: torch.Tensor) -> torch.Tensor:
    """Return float mask of visible non-empty near cells (matter, hot gas, or other bodies; never own body)."""
    has_signal = torch.sum(torch.abs(near_raw[:, :CONTRAST_CHANNELS]), dim=-1) > 1e-6
    non_gas = near_raw[:, _STATE_CH] < 0.9
    hot_gas = near_raw[:, _TEMP_CH] > 0.25
    other_body = near_raw[:, _PRESENCE_CH] > 0.5 if near_raw.shape[1] > _PRESENCE_CH else False
    _, _, non_self = _coordinates(near_raw.device)
    return (non_self & ((has_signal & (non_gas | hot_gas)) | other_body)).float()


def _near_summary(
    near_enc: torch.Tensor,
    q_near: torch.Tensor,
    b_near: torch.Tensor,
    log_temp_near: torch.Tensor,
    hit_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute softmax WTA attended `(dx, dy, dz, hit_mass, features)` over the 3x3x3 near patch."""
    k_near = q_near.shape[1]
    temp = torch.clamp(torch.exp(log_temp_near), 0.2, 12.0)
    logits = temp[None, :] * (near_enc @ q_near + b_near[None, :])
    if hit_mask is not None:
        logits = torch.where(hit_mask[:, None] > 0.5, logits, -1e4)
    logits_ext = torch.cat([logits, logits.new_zeros((1, k_near))], dim=0)
    attn = torch.softmax(logits_ext, dim=0)[:_NEAR_SLOTS, :]
    mass = torch.sum(attn, dim=0)
    _, near, _ = _coordinates(near_enc.device)
    coords = attn.T @ near
    what = attn.T @ near_enc
    return torch.cat([coords, mass[:, None], what], dim=-1).reshape(-1)


def _encode_field(
    raw: torch.Tensor,
    ret_w: torch.Tensor,
    ret_b: torch.Tensor,
    hit_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(encoded, mean)` for a 27-slot field using scene-contrast retinal features."""
    if hit_mask is not None:
        mean = torch.sum(raw[:, :CONTRAST_CHANNELS] * hit_mask[:, None], dim=0) / hit_mask.sum().clamp_min(1.0)
        contrast = (raw[:, :CONTRAST_CHANNELS] - mean[None, :]) * hit_mask[:, None]
        enc = torch.tanh(torch.cat([raw, contrast], dim=-1) @ ret_w + ret_b[None, :]) * hit_mask[:, None]
        return enc, mean
    mean = torch.mean(raw[:, :CONTRAST_CHANNELS], dim=0)
    feat = torch.cat([raw, raw[:, :CONTRAST_CHANNELS] - mean[None, :]], dim=-1)
    return torch.tanh(feat @ ret_w + ret_b[None, :]), mean


def retinal_traces(genome: dict, carry: dict) -> dict:
    """Finish the preceding decision's eligibility once the world has resolved movement and eating."""
    sample = carry["ret_input"]
    if "ret_mean" in carry:
        sample = torch.cat([sample, sample[:CONTRAST_CHANNELS] - carry["ret_mean"]])
    encoded = torch.tanh(sample @ carry["ret_w"] + genome.get("sal_ret_b0", 0.0))
    decay = sigmoid(genome["ret_logit_trace"])

    def update(old, pre, post):
        return decay * old + genome["ret_a"] * torch.outer(pre, post) + genome["ret_b"] * pre[:, None]

    trace = update(carry["ret_e"], sample, encoded)
    if "ret_mask" in genome:
        trace = trace * (genome["ret_mask"] > 0.5)[None, :]
    result = {"ret_e": trace}
    if "sal_eq_far" in carry:
        salience = torch.tanh(encoded @ carry["sal_q_far"] + genome["sal_b_far"])
        query = update(carry["sal_eq_far"], encoded, salience)
        # Bias can produce a nonzero encoding even before the first decision.
        result["sal_eq_far"] = torch.where(carry["started"], query, carry["sal_eq_far"])
    return result


def update_salience_attention(brain, genome: dict, carry: dict, obs, started, m) -> dict:
    """Run scene-contrast hit-gated retinal encoding and plastic WTA attention."""
    ret_w0 = torch.clamp(genome["ret_w0"], -W_MAX, W_MAX)
    ret_w_prev = torch.where(started, carry["ret_w"], ret_w0)
    ret_eta = torch.clamp(torch.exp(genome["ret_log_eta"]), 0.0, 0.5)
    ret_decay = torch.clamp(torch.exp(genome["ret_log_decay"]), 0.0, 1.0)
    ret_w = torch.clamp(ret_w_prev + ret_decay * (ret_w0 - ret_w_prev) + ret_eta * m * carry["ret_e"], -W_MAX, W_MAX)

    near_raw = obs.spatial[:_NEAR_SLOTS]
    far_raw = obs.spatial[_NEAR_SLOTS:]
    ret_b = genome["sal_ret_b0"]
    far_hit = (far_raw[:, _HIT_PROX_CH] > 0.0).float()
    near_hit = _near_hit_mask(near_raw)
    far_enc, _ = _encode_field(far_raw, ret_w, ret_b, far_hit if brain.sal_far_rays else None)
    near_enc, near_mean = _encode_field(near_raw, ret_w, ret_b, near_hit)
    aim_feat = torch.cat([obs.aim_features, obs.aim_features[:CONTRAST_CHANNELS] - near_mean])
    aim_enc = torch.tanh(aim_feat @ ret_w + ret_b)

    parts: list[torch.Tensor] = []
    sal_q_far = None
    if brain.sal_k_far > 0:
        q0 = torch.clamp(genome["sal_q_far0"], -W_MAX, W_MAX)
        q_prev = torch.where(started, carry["sal_q_far"], q0)
        sal_q_far = torch.clamp(q_prev + ret_decay * (q0 - q_prev) + ret_eta * m * carry["sal_eq_far"], -W_MAX, W_MAX)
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
        "x": torch.cat(parts),
        "ret_w": ret_w,
        "ret_mean": near_mean,
        "sal_q_far": sal_q_far,
    }
