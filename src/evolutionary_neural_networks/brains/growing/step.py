"""Update the sensory signals and recurrent state for one growing brain."""

from __future__ import annotations

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.attention import retinal_traces, update_salience_attention
from evolutionary_neural_networks.brains.growing.config import active_layers, input_groups
from evolutionary_neural_networks.brains.growing.plastic_layers import plastic_features
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.brains.plasticity import (
    W_MAX,
    _eligibility,
    _eligibility_terms,
    decay_weights,
    sigmoid,
)


def _node_masks(brain, genome: dict, carry: dict, started: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Active-node masks: carry state after birth, genome mask on step 0, outputs always active."""
    node_mask_b = torch.where(started, carry["node_mask"].bool(), genome["node_mask"] > 0.5)
    node_mask_b[brain.h_max :] = True
    return node_mask_b, node_mask_b.float()


def _rigl_params(genome: dict) -> dict:
    """Stage 3 growth/pruning parameters with the original defaults for older genomes."""
    return {
        "grow_decay": sigmoid(genome["logit_grow_decay"]) if "logit_grow_decay" in genome else 0.88,
        "theta_grow": torch.exp(genome["log_theta_grow"]) if "log_theta_grow" in genome else torch.inf,
        "prune_thresh": torch.exp(genome["log_prune_thresh"]) if "log_prune_thresh" in genome else 0.0,
        "prune_steps": genome["log_prune_steps"].exp().clamp_min(1.0) if "log_prune_steps" in genome else torch.inf,
    }


def _update_hormones(brain, genome: dict, carry: dict, started: torch.Tensor, m, state_prev, eta, noise) -> dict:
    if brain.n_hormones == 0:
        return {"hormones": None, "eta_eff": eta, "noise_eff": noise, "h_gain": 1.0, "h_bias": 0.0, "m_col": m}
    # ADR 0006: unlabeled slow hormone channels released by active neurons + M(t) modulate gain/bias/plasticity.
    h_prev = carry["hormones"]
    h_decay = torch.clamp(sigmoid(genome["hormone_logit_decay"]), 0.0, 0.99)
    release = torch.tanh(genome["hormone_emit"] @ state_prev + genome["hormone_m_emit"] * m)
    hormones = torch.where(started, h_decay * h_prev + (1.0 - h_decay) * release, torch.zeros_like(h_prev))
    if brain.hormones_phasic:
        # Phasic contrast (`release - h_prev`): instantaneous surge/dip relative to each channel's tonic level.
        phasic = torch.where(started, release - h_prev, torch.zeros_like(h_prev))
        m_eff = (
            torch.clamp(
                m + hormones @ genome["hormone_rec_plast"] + phasic @ genome["hormone_rec_phasic_plast"],
                -2.0,
                2.0,
            )
            * started.float()
        )
        h_bias = hormones @ genome["hormone_rec_bias"] + phasic @ genome["hormone_rec_phasic_bias"]
    else:
        m_eff = torch.clamp(m + hormones @ genome["hormone_rec_plast"], -2.0, 2.0) * started.float()
        h_bias = hormones @ genome["hormone_rec_bias"]
    return {
        "hormones": hormones,
        "eta_eff": eta * torch.exp(torch.clamp(hormones @ genome["hormone_rec_eta"], -2.0, 2.0)),
        "noise_eff": noise * torch.exp(torch.clamp(hormones @ genome["hormone_rec_noise"], -2.0, 2.0)),
        "h_gain": torch.clamp(1.0 + hormones @ genome["hormone_rec_gain"], 0.1, 3.0),
        "h_bias": h_bias,
        "m_col": m_eff[:, None],
    }


def _step_rng(brain, carry_rng):
    """Step RNG split: three-way with jump bits for level brains, two-way otherwise (same keys as inline)."""
    if brain.levels:
        rng, k_n, k_jump = randomness.split(carry_rng, 3)
        return rng, k_n, randomness.bits(k_jump, (2,))
    rng, k_n = randomness.split(carry_rng)
    return rng, k_n, None


def _update_retina(brain, genome: dict, carry: dict, obs, started, m) -> dict:
    """Retinal encoding of the observation: plastic filter update first, then the flattened input vector."""
    if not brain.retina:
        return {"x": torch.cat([obs.spatial.reshape(-1), obs.scalar]), "ret_w": None, "ret_e": None}
    traces = retinal_traces(genome, carry)
    # Keep the forward view as the fallback. Only an actual meal replaces it during action resolution.
    previous = {**carry, **traces}
    if brain.salience:
        result = update_salience_attention(brain, genome, previous, obs, started, m)
    else:
        result = _encode_retina(brain, genome, previous, obs, started, m)
    return {**result, **traces, "ret_input": obs.aim_features}


def _encode_retina(brain, genome, carry, obs, started, m):
    # Update the shared retinal weights from M(t) and the previous trace before viewing obs(t).
    ret_w0 = torch.clamp(genome["ret_w0"], -W_MAX, W_MAX)
    ret_w_prev = torch.where(started, carry["ret_w"], ret_w0)
    ret_eta = torch.exp(genome["ret_log_eta"])
    ret_decay = torch.clamp(torch.exp(genome["ret_log_decay"]), 0.0, 1.0)
    ret_dw = m * carry["ret_e"]
    kept = decay_weights(ret_w_prev, ret_decay, ret_w0 if brain.inherit_decay else None)
    ret_w = torch.clamp(kept + ret_eta * ret_dw, -W_MAX, W_MAX)
    ret_mask = (genome["ret_mask"] > 0.5).float() if "ret_mask" in genome else None
    if ret_mask is not None:
        ret_w = ret_w * ret_mask[None, :]
    encoded = torch.tanh(obs.spatial @ ret_w)
    if ret_mask is not None:
        encoded = encoded * ret_mask[None, :]
    x = torch.cat([encoded.reshape(-1), obs.scalar])
    return {"x": x, "ret_w": ret_w}


def _update_predictive_coding(
    brain, genome: dict, carry: dict, started, x, state_prev, node_mask, w, conn_mask
) -> dict:
    """ADR 0004 prediction-error updates for P, Q, and hidden weights (no-op values when PC is off)."""
    off = {"w": w, "pc_P": None, "pc_Q": None, "pc_err_mse": None, "eta_homeo": None, "target_act": None}
    if not brain.predictive:
        return off
    # ADR 0004: local prediction error err = x(t) - P [h(t-1), y(t-1)] updates P (delta rule), Q (loop
    # alignment toward P_h^T), and hidden-only weights w[:h_max, :] (output rows still learn only from M(t)).
    eta_p = torch.exp(genome["pc_log_eta_p"])
    eta_f = torch.exp(genome["pc_log_eta_f"])
    eta_q = torch.exp(genome["pc_log_eta_q"])
    pc_decay = torch.clamp(torch.exp(genome["pc_log_decay"]), 0.0, 1.0)
    eta_homeo = torch.exp(genome["pc_log_homeo"])
    target_act = sigmoid(genome["pc_logit_target"])
    started_f = started.float()
    err = torch.clamp(x - carry["pc_x_hat"], -2.0, 2.0) * started_f
    pc_err_mse = torch.mean(err**2)
    pc_P = (
        torch.clamp((1.0 - pc_decay) * carry["pc_P"] + eta_p * torch.outer(err, state_prev), -W_MAX, W_MAX)
        * node_mask[None, :]
    )
    q_prev = carry["pc_Q"] * node_mask[: brain.h_max, None]
    pc_Q = (
        torch.where(
            started,
            torch.clamp((1.0 - pc_decay) * q_prev + eta_q * torch.outer(state_prev[: brain.h_max], err), -W_MAX, W_MAX),
            q_prev,
        )
        * node_mask[: brain.h_max, None]
    )
    delta_h = torch.clamp(q_prev @ err, -2.0, 2.0) * node_mask[: brain.h_max]
    dw_pc_h = eta_f * torch.outer(delta_h, carry["last_pre"])
    hidden = torch.clamp(w[: brain.h_max] + dw_pc_h, -W_MAX, W_MAX)
    w_pc = torch.cat((hidden, w[brain.h_max :])) * conn_mask
    return {
        "w": w_pc,
        "pc_P": pc_P,
        "pc_Q": pc_Q,
        "pc_err_mse": pc_err_mse,
        "eta_homeo": eta_homeo,
        "target_act": target_act,
    }


def _sparse_drive(values, syn):
    """Sum sorted inputs in a fixed order so identical agents receive matching drives on GPU."""

    # A row without inputs has a sentinel index. Reuse the prior count so its drive is zero.
    ends = syn["ends"]
    counts = torch.where(ends == values.shape[0], 0, ends + 1).cummax(dim=0).values
    # Double precision keeps small inputs when subtracting the sum for preceding neurons.
    prefix = torch.cumsum(values, dim=0, dtype=torch.float64)
    totals = torch.cat((prefix.new_zeros((1,)), prefix))
    return torch.diff(totals[counts], prepend=totals[:1]).to(values.dtype)


def _layer_gates(genome):
    """Ignore reserved capacity beyond this genome's inherited depth."""
    return torch.where(active_layers(genome), genome["layer_gate"], 0.0)


def _sensory_inputs(brain, genome, x, state_prev, obs, carry, signal):
    """Track the strongest contributing input for each projected feature's plasticity rule."""
    camera = obs.camera
    sees_camera = camera is not None
    parts = [x, state_prev]
    if brain.config.camera_grid:
        # Keep the recurrent slots and their associated filter columns together at the end of the projection.
        grid = obs.camera_grid if sees_camera else None
        parts.insert(0, grid if grid is not None else x.new_zeros(brain.config.grid_inputs))
    if brain.config.camera:
        if camera is None:
            camera = x.new_zeros(CAMERA_INPUTS)
        parts.append(camera)
    inputs = torch.cat(parts)
    groups = brain.input_group
    if groups is not None and groups.device != inputs.device:
        groups = input_groups(brain.config, device=inputs.device)
    if brain.config.plastic_layers:
        return plastic_features(genome, carry, inputs, groups, signal, sees_camera)
    if "input_w" in genome:
        weights = genome["input_w"]
        if groups is not None:
            groups = groups[(weights * inputs).abs().argmax(dim=1)]
        inputs = torch.tanh(weights @ inputs + genome["input_bias"])
    return inputs, groups, {}


def _mix_layers(genome, features, groups):
    gates = _layer_gates(genome)
    weights_by_layer = genome["layer_w"]
    if gates.ndim > 1:
        gates = gates.flatten(0, -2)
        weights_by_layer = weights_by_layer.flatten(0, -4)
    for layer in range(gates.shape[-1]):
        gate = gates[..., layer, None]
        weights = weights_by_layer[..., layer, :, :]
        values = features.unsqueeze(-1)
        mixed = gate * torch.tanh((weights @ values).squeeze(-1))
        kept = (1.0 - gate) * features
        if groups is not None:
            source = (weights * features.unsqueeze(-2)).abs().argmax(dim=-1)
            groups = torch.where(mixed.abs() > kept.abs(), groups.gather(-1, source), groups)
        features = torch.where(gate == 0, features, kept + mixed)
    return features, groups


def _recurrent_step(brain, genome: dict, pre, groups, state_prev, w, horm: dict, node_mask, retain, syn: dict, k_n):
    """Single CTRNN-style recurrent step over all active nodes (loops allowed, no topological sort)."""
    n_vec = horm["noise_eff"] * randomness.normal(k_n, (brain.m,)) * node_mask
    if brain.slots:
        pre_s = pre[syn["src"]]
        if brain.levels:
            # Keep the original reduction order for quantized brains.
            hits = syn["dst"][None, :] == torch.arange(brain.m, device=w.device)[:, None]
            drive = torch.sum(torch.where(hits, (w * pre_s)[None, :], 0.0), dim=1)
        elif "dense_index" in genome:
            # Keep the dense dot product's reduction order while storing only active weights and traces.
            size = brain.m * brain.n_nodes
            dense = w.new_zeros(size + brain.slots).scatter(0, genome["dense_index"], w)
            drive = dense[:size].view(brain.m, brain.n_nodes) @ pre
        else:
            drive = _sparse_drive(w * pre_s, syn)
    else:
        pre_s = None
        drive = w @ pre
    if not brain.config.projection_width and brain.config.residual_layers:
        drive = drive * node_mask
        gates = _layer_gates(genome)
        for layer in range(gates.shape[0]):
            residual = torch.tanh(genome["layer_w"][layer] @ drive)
            drive = torch.where(gates[layer] == 0, drive, drive + gates[layer] * residual) * node_mask
    raw = torch.tanh(horm["h_gain"] * drive + horm["h_bias"] + n_vec)
    state = (retain * state_prev + (1.0 - retain) * raw) * node_mask
    return {"pre": pre, "state": state, "y": state[brain.h_max :], "pre_s": pre_s, "n_vec": n_vec, "groups": groups}


def _update_traces(brain, genome: dict, started, state, state_prev, rec: dict, syn: dict, trace):
    groups = rec["groups"]
    # A dense motor row should take a similar step when the feature width changes.
    scale = rec["pre"].square().sum().clamp_min(1.0) if brain.config.plastic_layers else None
    if brain.slots:
        rule = genome["abcde"][:, syn["dst"]]
        if groups is not None:
            rule = rule + genome["rule_offset"][groups[syn["src"]], :, syn["dst"]].T
        elig = _eligibility_terms(*rule, rec["pre_s"], state[syn["dst"]], rec["n_vec"][syn["dst"]])
        if brain.stdp:
            d_post = (state - state_prev) * started.float()
            elig = elig + (genome["stdp_f"] * d_post)[syn["dst"]] * rec["pre_s"]
        if scale is not None:
            elig = elig / scale
        return (trace * syn["e_prev"] + elig) * syn["on_f"]
    if groups is not None:
        # The shared rule of the target neuron plus the offset for this kind of input: `(5, m, n_nodes)`.
        rule = genome["abcde"][:, :, None] + torch.movedim(genome["rule_offset"][groups], 0, -1)
        elig = _eligibility_terms(*rule, rec["pre"][None, :], state[:, None], rec["n_vec"][:, None])
    else:
        elig = _eligibility(genome["abcde"], rec["pre"], state, rec["n_vec"])
    if brain.stdp:
        # Local differential Hebbian / asymmetric STDP term: F_i * (post_i(t) - post_i(t-1)) * pre_j(t).
        d_post = (state - state_prev) * started.float()
        elig = elig + (genome["stdp_f"] * d_post)[:, None] * rec["pre"][None, :]
    if scale is not None:
        elig = elig / scale
    return (trace * syn["e_prev"] + elig) * syn["conn_mask"]


def _next_carry(
    brain,
    genome: dict,
    carry,
    syn: dict,
    horm: dict,
    retina: dict,
    pc: dict,
    rec: dict,
    node_mask_b,
    energy,
    rng,
) -> dict:
    new_carry = {
        "node_mask": node_mask_b,
        "state": rec["state"],
        "last_pre": rec["pre"],
        "last_energy": energy,
        "started": torch.ones_like(carry["started"]),
        "rng": rng,
    }
    if brain.slots:
        if brain.levels:
            new_carry["syn_level"] = syn["lvl"].to(torch.int8)
        else:
            new_carry["w"] = syn["w"]
        new_carry["syn_e"] = syn["e"]
        if brain.list_rigl:
            new_carry.update(
                {
                    "syn_src": syn["src"],
                    "syn_dst": syn["dst"],
                    "syn_on": syn["on_b"],
                    "syn_age": syn["syn_age"],
                    "cand_src": syn["cand_src"],
                    "cand_dst": syn["cand_dst"],
                    "cand_score": syn["cand_score"],
                    "grow_step": carry["grow_step"] + 1,
                }
            )
    else:
        new_carry["e"] = syn["e"]
        new_carry["conn_mask"] = syn["conn_mask_b"]
        if brain.levels:
            new_carry["level"] = syn["lvl"].to(torch.int8)
        else:
            new_carry["w"] = syn["w"]
    return _carry_extras(brain, new_carry, syn, horm, retina, pc)


def _carry_extras(brain, new_carry: dict, syn: dict, horm: dict, retina: dict, pc: dict) -> dict:
    if brain.dense_rigl:
        new_carry["grow_score"] = syn["grow_score"]
        new_carry["prune_age"] = syn["prune_age"]
    if horm["hormones"] is not None:
        new_carry["hormones"] = horm["hormones"]
    if brain.retina:
        new_carry["ret_w"] = retina["ret_w"]
        new_carry["ret_e"] = retina["ret_e"]
        new_carry["ret_input"] = retina["ret_input"]
    if brain.salience:
        new_carry["ret_mean"] = retina["ret_mean"]
    if brain.sal_k_far > 0:
        new_carry["sal_q_far"] = retina["sal_q_far"]
        new_carry["sal_eq_far"] = retina["sal_eq_far"]
    if brain.predictive:
        new_carry["pc_P"] = pc["pc_P"]
        new_carry["pc_Q"] = pc["pc_Q"]
        new_carry["pc_x_hat"] = syn["pc_x_hat"]
        new_carry["pc_err_mse"] = pc["pc_err_mse"]
        new_carry["pc_h_act"] = syn["pc_h_act"]
    return new_carry
