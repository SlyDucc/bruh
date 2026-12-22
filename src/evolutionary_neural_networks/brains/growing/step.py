"""Signal and recurrence stage helpers for `GrowingBrain.apply`: plain calls, no extra `jit` boundaries."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.attention import update_salience_attention
from evolutionary_neural_networks.brains.plasticity import (
    M_SCALE,
    REPRODUCE_SIGNAL,
    W_MAX,
    _eligibility,
    _eligibility_terms,
    decay_weights,
)


def _modulator_signal(carry: dict, obs) -> tuple[jnp.ndarray, jnp.ndarray]:
    """`M(t)` and the started flag: reproduce signal on birth, else `tanh(reward_delta / M_SCALE)`, zero pre-start."""
    born = jnp.asarray(obs.born, jnp.bool_)
    started = jnp.asarray(carry["started"], jnp.bool_)
    m = jnp.where(born, REPRODUCE_SIGNAL, jnp.tanh(obs.reward_delta / M_SCALE)) * started.astype(jnp.float32)
    return m, started


def _node_masks(brain, genome: dict, carry: dict, started: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Active-node masks: carry state after birth, genome mask on step 0, outputs always active."""
    node_mask_b = jnp.where(started, jnp.asarray(carry["node_mask"], jnp.bool_), genome["node_mask"] > 0.5)
    node_mask_b = node_mask_b.at[brain.h_max :].set(True)
    return node_mask_b, node_mask_b.astype(jnp.float32)


def _rigl_params(genome: dict) -> dict:
    """Stage 3 growth/pruning parameters with the original defaults for older genomes."""
    return {
        "grow_decay": jax.nn.sigmoid(genome["logit_grow_decay"]) if "logit_grow_decay" in genome else jnp.asarray(0.88),
        "theta_grow": jnp.exp(genome["log_theta_grow"]) if "log_theta_grow" in genome else jnp.asarray(jnp.inf),
        "prune_thresh": jnp.exp(genome["log_prune_thresh"]) if "log_prune_thresh" in genome else jnp.asarray(0.0),
        "prune_steps": jnp.maximum(jnp.exp(genome["log_prune_steps"]), 1.0)
        if "log_prune_steps" in genome
        else jnp.asarray(jnp.inf),
    }


def _update_hormones(brain, genome: dict, carry: dict, started: jnp.ndarray, m, state_prev, eta, noise) -> dict:
    """Slow hormone state and the effective modulator/gain/bias/plasticity signals for this step."""
    if brain.n_hormones == 0:
        return {"hormones": None, "eta_eff": eta, "noise_eff": noise, "h_gain": 1.0, "h_bias": 0.0, "m_col": m}
    # ADR 0006: unlabeled slow hormone channels released by active neurons + M(t) modulate gain/bias/plasticity.
    h_prev = carry["hormones"]
    h_decay = jnp.clip(jax.nn.sigmoid(genome["hormone_logit_decay"]), 0.0, 0.99)
    release = jnp.tanh(genome["hormone_emit"] @ state_prev + genome["hormone_m_emit"] * m)
    hormones = jnp.where(started, h_decay * h_prev + (1.0 - h_decay) * release, jnp.zeros_like(h_prev))
    if brain.hormones_phasic:
        # Phasic contrast (`release - h_prev`): instantaneous surge/dip relative to each channel's tonic level.
        phasic = jnp.where(started, release - h_prev, jnp.zeros_like(h_prev))
        m_eff = jnp.clip(
            m + hormones @ genome["hormone_rec_plast"] + phasic @ genome["hormone_rec_phasic_plast"],
            -2.0,
            2.0,
        ) * started.astype(jnp.float32)
        h_bias = hormones @ genome["hormone_rec_bias"] + phasic @ genome["hormone_rec_phasic_bias"]
    else:
        m_eff = jnp.clip(m + hormones @ genome["hormone_rec_plast"], -2.0, 2.0) * started.astype(jnp.float32)
        h_bias = hormones @ genome["hormone_rec_bias"]
    return {
        "hormones": hormones,
        "eta_eff": eta * jnp.exp(jnp.clip(hormones @ genome["hormone_rec_eta"], -2.0, 2.0)),
        "noise_eff": noise * jnp.exp(jnp.clip(hormones @ genome["hormone_rec_noise"], -2.0, 2.0)),
        "h_gain": jnp.clip(1.0 + hormones @ genome["hormone_rec_gain"], 0.1, 3.0),
        "h_bias": h_bias,
        "m_col": m_eff[:, None],
    }


def _step_rng(brain, carry_rng):
    """Step RNG split: three-way with jump bits for level brains, two-way otherwise (same keys as inline)."""
    if brain.levels:
        rng, k_n, k_jump = jax.random.split(carry_rng, 3)
        return rng, k_n, jax.random.bits(k_jump, (2,), jnp.uint32)
    rng, k_n = jax.random.split(carry_rng)
    return rng, k_n, None


def _update_retina(brain, genome: dict, carry: dict, obs, started, m) -> dict:
    """Retinal encoding of the observation: plastic filter update first, then the flattened input vector."""
    if not brain.retina:
        return {"x": jnp.concatenate([obs.spatial.reshape(-1), obs.scalar]), "ret_w": None, "ret_e": None}
    if brain.salience:
        return update_salience_attention(brain, genome, carry, obs, started, m)
    # Update the shared retinal weights from M(t) and the previous trace before viewing obs(t).
    ret_w0 = jnp.clip(genome["ret_w0"], -W_MAX, W_MAX)
    ret_w_prev = jnp.where(started, carry["ret_w"], ret_w0)
    ret_eta = jnp.exp(genome["ret_log_eta"])
    ret_decay = jnp.clip(jnp.exp(genome["ret_log_decay"]), 0.0, 1.0)
    ret_trace = jax.nn.sigmoid(genome["ret_logit_trace"])
    ret_dw = m * carry["ret_e"]
    kept = decay_weights(ret_w_prev, ret_decay, ret_w0 if brain.inherit_decay else None)
    ret_w = jnp.clip(kept + ret_eta * ret_dw, -W_MAX, W_MAX)
    ret_mask = (genome["ret_mask"] > 0.5).astype(jnp.float32) if "ret_mask" in genome else None
    if ret_mask is not None:
        ret_w = ret_w * ret_mask[None, :]
    encoded = jnp.tanh(obs.spatial @ ret_w)
    if ret_mask is not None:
        encoded = encoded * ret_mask[None, :]
    x = jnp.concatenate([encoded.reshape(-1), obs.scalar])
    u_a = obs.aim_features
    v_a = jnp.tanh(u_a @ ret_w)
    if ret_mask is not None:
        v_a = v_a * ret_mask
    ret_e = ret_trace * carry["ret_e"] + genome["ret_a"] * jnp.outer(u_a, v_a) + genome["ret_b"] * u_a[:, None]
    if ret_mask is not None:
        ret_e = ret_e * ret_mask[None, :]
    return {"x": x, "ret_w": ret_w, "ret_e": ret_e}


def _update_predictive_coding(
    brain, genome: dict, carry: dict, started, x, state_prev, node_mask, w, conn_mask
) -> dict:
    """ADR 0004 prediction-error updates for P, Q, and hidden weights (no-op values when PC is off)."""
    off = {"w": w, "pc_P": None, "pc_Q": None, "pc_err_mse": None, "eta_homeo": None, "target_act": None}
    if not brain.predictive:
        return off
    # ADR 0004: local prediction error err = x(t) - P [h(t-1), y(t-1)] updates P (delta rule), Q (loop
    # alignment toward P_h^T), and hidden-only weights w[:h_max, :] (output rows still learn only from M(t)).
    eta_p = jnp.exp(genome["pc_log_eta_p"])
    eta_f = jnp.exp(genome["pc_log_eta_f"])
    eta_q = jnp.exp(genome["pc_log_eta_q"])
    pc_decay = jnp.clip(jnp.exp(genome["pc_log_decay"]), 0.0, 1.0)
    eta_homeo = jnp.exp(genome["pc_log_homeo"])
    target_act = jax.nn.sigmoid(genome["pc_logit_target"])
    started_f = started.astype(jnp.float32)
    err = jnp.clip(x - carry["pc_x_hat"], -2.0, 2.0) * started_f
    pc_err_mse = jnp.mean(err**2)
    pc_P = (
        jnp.clip((1.0 - pc_decay) * carry["pc_P"] + eta_p * jnp.outer(err, state_prev), -W_MAX, W_MAX)
        * node_mask[None, :]
    )
    q_prev = carry["pc_Q"] * node_mask[: brain.h_max, None]
    pc_Q = (
        jnp.where(
            started,
            jnp.clip((1.0 - pc_decay) * q_prev + eta_q * jnp.outer(state_prev[: brain.h_max], err), -W_MAX, W_MAX),
            q_prev,
        )
        * node_mask[: brain.h_max, None]
    )
    delta_h = jnp.clip(q_prev @ err, -2.0, 2.0) * node_mask[: brain.h_max]
    dw_pc_h = eta_f * jnp.outer(delta_h, carry["last_pre"])
    w_pc = w.at[: brain.h_max, :].set(jnp.clip(w[: brain.h_max, :] + dw_pc_h, -W_MAX, W_MAX)) * conn_mask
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

    def combine(left, right):
        dst, x = left
        other, y = right
        return other, jnp.where(dst == other, x + y, y)

    _, totals = jax.lax.associative_scan(combine, (syn["dst"], values))
    return totals.at[syn["ends"]].get(mode="fill", fill_value=0.0)


def _recurrent_step(brain, x, state_prev, w, horm: dict, node_mask, retain, syn: dict, k_n) -> dict:
    """Single CTRNN-style recurrent step over all active nodes (loops allowed, no topological sort)."""
    pre = jnp.concatenate([x, state_prev])
    n_vec = horm["noise_eff"] * jax.random.normal(k_n, (brain.m,)) * node_mask
    if brain.slots:
        pre_s = pre[syn["src"]]
        if brain.levels:
            # Keep the original reduction order for quantized brains.
            hits = syn["dst"][None, :] == jnp.arange(brain.m)[:, None]
            drive = jnp.sum(jnp.where(hits, (w * pre_s)[None, :], 0.0), axis=1)
        else:
            drive = _sparse_drive(w * pre_s, syn)
    else:
        pre_s = None
        drive = w @ pre
    raw = jnp.tanh(horm["h_gain"] * drive + horm["h_bias"] + n_vec)
    state = (retain * state_prev + (1.0 - retain) * raw) * node_mask
    return {"pre": pre, "state": state, "y": state[brain.h_max :], "pre_s": pre_s, "n_vec": n_vec}


def _update_traces(brain, genome: dict, started, state, state_prev, rec: dict, syn: dict, trace):
    """Eligibility trace update on active connections, with the optional STDP term."""
    if brain.slots:
        rule = genome["abcde"][:, syn["dst"]]
        if brain.config.input_rules:
            rule = rule + genome["rule_offset"][brain.input_group[syn["src"]], :, syn["dst"]].T
        a, b, c, d, en = rule
        post_s = state[syn["dst"]]
        elig = (
            a * post_s * rec["pre_s"] + b * rec["pre_s"] + c * post_s + d + en * rec["n_vec"][syn["dst"]] * rec["pre_s"]
        )
        if brain.stdp:
            d_post = (state - state_prev) * started.astype(jnp.float32)
            elig = elig + (genome["stdp_f"] * d_post)[syn["dst"]] * rec["pre_s"]
        return (trace * syn["e_prev"] + elig) * syn["on_f"]
    if brain.config.input_rules:
        # The shared rule of the target neuron plus the offset for this kind of input: `(5, m, n_nodes)`.
        rule = genome["abcde"][:, :, None] + jnp.moveaxis(genome["rule_offset"][brain.input_group], 0, -1)
        elig = _eligibility_terms(*rule, rec["pre"][None, :], state[:, None], rec["n_vec"][:, None])
    else:
        elig = _eligibility(genome["abcde"], rec["pre"], state, rec["n_vec"])
    if brain.stdp:
        # Local differential Hebbian / asymmetric STDP term: F_i * (post_i(t) - post_i(t-1)) * pre_j(t).
        d_post = (state - state_prev) * started.astype(jnp.float32)
        elig = elig + (genome["stdp_f"] * d_post)[:, None] * rec["pre"][None, :]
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
    node_mask_f,
    energy,
    rng,
) -> dict:
    """Next life carry from the final synapse state, with this step's size cost."""
    step_cost = brain._size_cost(
        syn["conn_mask"], node_mask_f, genome, jnp.abs(syn["lvl"]).sum() if brain.levels else None
    )
    new_carry = {
        "node_mask": node_mask_b,
        "state": rec["state"],
        "last_pre": rec["pre"],
        "last_energy": energy,
        "last_cost": step_cost,
        "started": jnp.asarray(True, jnp.bool_),
        "rng": rng,
    }
    if brain.slots:
        if brain.levels:
            new_carry["syn_level"] = syn["lvl"].astype(jnp.int8)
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
            new_carry["level"] = syn["lvl"].astype(jnp.int8)
        else:
            new_carry["w"] = syn["w"]
    return _carry_extras(brain, new_carry, syn, horm, retina, pc)


def _carry_extras(brain, new_carry: dict, syn: dict, horm: dict, retina: dict, pc: dict) -> dict:
    """Optional carry fields: dense RigL scores, hormones, retina state, and predictive-coding state."""
    if brain.dense_rigl:
        new_carry["grow_score"] = syn["grow_score"]
        new_carry["prune_age"] = syn["prune_age"]
    if horm["hormones"] is not None:
        new_carry["hormones"] = horm["hormones"]
    if brain.retina:
        new_carry["ret_w"] = retina["ret_w"]
        new_carry["ret_e"] = retina["ret_e"]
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
