"""Structural edits of one `GrowingBrain` genome: add or delete a connection, a neuron, or a retina channel.

Each edit takes a probability and returns a new genome, so it works under `jax.vmap` and `jax.jit`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.config import (
    _HORMONE_NODE_KEYS,
    NEW_CONN_STD,
    UNIT_START,
    _valid_pair_mask,
)
from evolutionary_neural_networks.brains.io import N_ACTIONS
from evolutionary_neural_networks.brains.plasticity import OJA_START, W_MAX


def add_connection(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """With probability `p_add`, activates one random inactive valid connection with a tiny weight."""
    k_do, k_pick, k_w = jax.random.split(rng, 3)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    eligible = _valid_pair_mask(node, n_in, ret_mask=params.get("ret_mask"), n_spatial=n_spatial) & (conn < 0.5)
    flat_el = eligible.reshape(-1)
    has_any = flat_el.any()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & has_any
    logits = jnp.where(flat_el, 0.0, -1e9)
    idx = jax.random.categorical(k_pick, logits)
    dst, src = idx // n_nodes, idx % n_nodes
    new_w = NEW_CONN_STD * jax.random.normal(k_w, ())
    conn_new = conn.at[dst, src].set(jnp.where(do_it, 1.0, conn[dst, src]))
    w0_new = w0.at[dst, src].set(jnp.where(do_it, new_w, w0[dst, src]))
    return {**params, "conn_mask": conn_new, "w0": w0_new}


def del_connection(rng, params: dict, p_del: float) -> dict:
    """With probability `p_del`, deactivates one random active connection (keeps at least 1 active)."""
    k_do, k_pick = jax.random.split(rng, 2)
    conn = params["conn_mask"]
    w0 = params["w0"]
    _, n_nodes = conn.shape
    active = conn > 0.5
    flat_act = active.reshape(-1)
    can_del = flat_act.sum() > 1
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & can_del
    logits = jnp.where(flat_act, 0.0, -1e9)
    idx = jax.random.categorical(k_pick, logits)
    dst, src = idx // n_nodes, idx % n_nodes
    conn_new = conn.at[dst, src].set(jnp.where(do_it, 0.0, conn[dst, src]))
    w0_new = w0.at[dst, src].set(jnp.where(do_it, 0.0, w0[dst, src]))
    return {**params, "conn_mask": conn_new, "w0": w0_new}


def add_neuron(rng, params: dict, p_add: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_add`, splits a random active connection A->B into A->h_new->B (function-preserving)."""
    k_do, k_pick = jax.random.split(rng, 2)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    free = node[:h_max] < 0.5
    has_free = free.any()
    h_new = jnp.argmax(free)
    flat_act = (conn > 0.5).reshape(-1)
    has_conn = flat_act.any()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & has_free & has_conn

    idx = jax.random.categorical(k_pick, jnp.where(flat_act, 0.0, -1e9))
    dst, src = idx // n_nodes, idx % n_nodes
    w_old = w0[dst, src]
    # Small linear-regime gain alpha >= 0.25 so tanh(alpha * u) * (w_old / alpha) approximates w_old * u.
    alpha = jnp.maximum(0.25, jnp.abs(w_old) / W_MAX)
    w_in = alpha
    w_out = jnp.clip(w_old / alpha, -W_MAX, W_MAX)

    node_new = node.at[h_new].set(jnp.where(do_it, 1.0, node[h_new]))
    conn_split = conn.at[dst, src].set(0.0).at[h_new, src].set(1.0).at[dst, n_in + h_new].set(1.0)
    w0_split = w0.at[dst, src].set(0.0).at[h_new, src].set(w_in).at[dst, n_in + h_new].set(w_out)
    retain_split = params["retain"].at[h_new].set(0.0)
    abcde_split = params["abcde"].at[:, h_new].set(0.0)
    oja_split = params["oja"].at[h_new].set(OJA_START)
    out = {
        **params,
        "node_mask": node_new,
        "conn_mask": jnp.where(do_it, conn_split, conn),
        "w0": jnp.where(do_it, w0_split, w0),
        "retain": jnp.where(do_it, retain_split, params["retain"]),
        "abcde": jnp.where(do_it, abcde_split, params["abcde"]),
        "oja": jnp.where(do_it, oja_split, params["oja"]),
    }
    for hk in _HORMONE_NODE_KEYS:
        if hk in out:
            out[hk] = jnp.where(do_it, out[hk].at[:, h_new].set(0.0), out[hk])
    if "stdp_f" in out:
        out["stdp_f"] = jnp.where(do_it, out["stdp_f"].at[h_new].set(0.0), out["stdp_f"])
    if "rule_offset" in out:
        out["rule_offset"] = jnp.where(do_it, out["rule_offset"].at[..., h_new].set(0.0), out["rule_offset"])
    if "log_unit" in out:
        # A free slot's unit drifts under mutation while unused; a new neuron starts from the fresh unit.
        fresh = out["log_unit"].at[h_new].set(jnp.log(UNIT_START))
        out["log_unit"] = jnp.where(do_it, fresh, out["log_unit"])
    return out


def del_neuron(rng, params: dict, p_del: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_del`, removes a random active hidden neuron and its incident connections."""
    k_do, k_pick = jax.random.split(rng, 2)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    act_h = node[:h_max] > 0.5
    has_h = act_h.any()
    h_del = jax.random.categorical(k_pick, jnp.where(act_h, 0.0, -1e9))
    # Only delete if at least one active connection remains outside the deleted neuron's row/column.
    row_mask = jnp.arange(m)[:, None] != h_del
    col_mask = jnp.arange(n_nodes)[None, :] != (n_in + h_del)
    keep_conn = row_mask & col_mask
    remaining = (conn * keep_conn).sum()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & has_h & (remaining >= 1.0)
    node_new = node.at[h_del].set(jnp.where(do_it, 0.0, node[h_del]))
    conn_new = jnp.where(do_it, conn * keep_conn, conn)
    w0_new = jnp.where(do_it, w0 * keep_conn, w0)
    out = {**params, "node_mask": node_new, "conn_mask": conn_new, "w0": w0_new}
    for hk in _HORMONE_NODE_KEYS:
        if hk in out:
            out[hk] = jnp.where(do_it, out[hk].at[:, h_del].set(0.0), out[hk])
    if "stdp_f" in out:
        out["stdp_f"] = jnp.where(do_it, out["stdp_f"].at[h_del].set(0.0), out["stdp_f"])
    if "rule_offset" in out:
        out["rule_offset"] = jnp.where(do_it, out["rule_offset"].at[..., h_del].set(0.0), out["rule_offset"])
    return out


def add_retina_channel(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """With probability `p_add`, activates one inactive retinal channel and wires one initial synapse from it."""
    if "ret_mask" not in params:
        return params
    k_do, k_w, k_a, k_b, k_sp, k_dst, k_cw = jax.random.split(rng, 7)
    rmask = params["ret_mask"]
    c_ret = int(rmask.shape[0])
    free = rmask < 0.5
    c_new = jnp.argmax(free)
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & free.any()
    c_cell = params["ret_w0"].shape[0]
    new_col = 0.3 * jax.random.normal(k_w, (c_cell,), jnp.float32)
    sp_idx = jax.random.randint(k_sp, (), 0, n_spatial)
    src = sp_idx * c_ret + c_new
    dst = jax.random.categorical(k_dst, jnp.where(params["node_mask"] > 0.5, 0.0, -1e9))
    new_conn_w = NEW_CONN_STD * jax.random.normal(k_cw, ())
    conn = params["conn_mask"]
    w0 = params["w0"]
    return {
        **params,
        "ret_mask": rmask.at[c_new].set(jnp.where(do_it, 1.0, rmask[c_new])),
        "ret_w0": jnp.where(do_it, params["ret_w0"].at[:, c_new].set(new_col), params["ret_w0"]),
        "ret_a": params["ret_a"]
        .at[c_new]
        .set(jnp.where(do_it, 0.3 * jax.random.normal(k_a, ()), params["ret_a"][c_new])),
        "ret_b": params["ret_b"]
        .at[c_new]
        .set(jnp.where(do_it, 0.3 * jax.random.normal(k_b, ()), params["ret_b"][c_new])),
        "ret_log_eta": params["ret_log_eta"]
        .at[c_new]
        .set(jnp.where(do_it, jnp.log(0.2), params["ret_log_eta"][c_new])),
        "ret_logit_trace": params["ret_logit_trace"]
        .at[c_new]
        .set(jnp.where(do_it, -2.0, params["ret_logit_trace"][c_new])),
        "ret_log_decay": params["ret_log_decay"]
        .at[c_new]
        .set(jnp.where(do_it, jnp.log(0.005), params["ret_log_decay"][c_new])),
        "conn_mask": conn.at[dst, src].set(jnp.where(do_it, 1.0, conn[dst, src])),
        "w0": w0.at[dst, src].set(jnp.where(do_it, new_conn_w, w0[dst, src])),
    }


def del_retina_channel(rng, params: dict, p_del: float, n_spatial: int = 54) -> dict:
    """With probability `p_del`, deactivates one unused active retinal channel (keeps at least 1 active)."""
    if "ret_mask" not in params:
        return params
    k_do, k_pick = jax.random.split(rng, 2)
    rmask = params["ret_mask"]
    act = rmask > 0.5
    c_ret = int(rmask.shape[0])
    n_sp_in = n_spatial * c_ret
    m, _n_nodes = params["conn_mask"].shape
    ch_syn = (params["conn_mask"][:, :n_sp_in].reshape(m, n_spatial, c_ret) > 0.5).sum(axis=(0, 1))
    unused = act & (ch_syn == 0)
    c_del = jax.random.categorical(k_pick, jnp.where(unused, 0.0, -1e9))
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & (act.sum() > 1) & unused.any()
    return {
        **params,
        "ret_mask": rmask.at[c_del].set(jnp.where(do_it, 0.0, rmask[c_del])),
    }
