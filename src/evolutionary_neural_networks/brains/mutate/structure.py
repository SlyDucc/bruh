"""Add or remove connections, neurons and retina channels in one growing genome without editing its parent."""

from __future__ import annotations

import math

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.config import (
    _HORMONE_NODE_KEYS,
    NEW_CONN_STD,
    UNIT_START,
    _valid_pair_mask,
)
from evolutionary_neural_networks.brains.io import N_ACTIONS
from evolutionary_neural_networks.brains.plasticity import OJA_START, W_MAX


def _pick(key, eligible):
    """Draw a flat index uniformly among eligible slots. The caller handles the empty case."""
    return randomness.categorical(key, torch.where(eligible.flatten(), 0.0, -1e9))


def _edit_edges(matrix, indices, values, enabled):
    """Scatter into a fresh matrix so batched children can share the same parent."""
    flat = matrix.flatten()
    indices = indices.reshape(-1)
    replacements = torch.where(enabled, values, flat.gather(0, indices))
    return flat.scatter(0, indices, replacements.to(flat.dtype)).view_as(matrix)


def add_connection(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """With probability `p_add`, activate one random inactive valid connection with a tiny weight."""
    k_do, k_pick, k_w = randomness.split(rng, 3)
    node, conn = params["node_mask"], params["conn_mask"]
    n_in = conn.shape[1] - conn.shape[0]
    eligible = _valid_pair_mask(node, n_in, ret_mask=params.get("ret_mask"), n_spatial=n_spatial) & (conn < 0.5)
    enabled = randomness.bernoulli(k_do, p_add) & eligible.any()
    idx = _pick(k_pick, eligible)
    return {
        **params,
        "conn_mask": _edit_edges(conn, idx, 1.0, enabled),
        "w0": _edit_edges(params["w0"], idx, NEW_CONN_STD * randomness.normal(k_w), enabled),
    }


def del_connection(rng, params: dict, p_del: float) -> dict:
    """With probability `p_del`, remove one random active connection unless it is the last."""
    k_do, k_pick = randomness.split(rng)
    active = params["conn_mask"] > 0.5
    enabled = randomness.bernoulli(k_do, p_del) & (active.sum() > 1)
    idx = _pick(k_pick, active)
    return {
        **params,
        "conn_mask": _edit_edges(params["conn_mask"], idx, 0.0, enabled),
        "w0": _edit_edges(params["w0"], idx, 0.0, enabled),
    }


def _clear_receptors(params, selected):
    return {
        name: torch.where(selected, 0.0, params[name])
        for name in (*_HORMONE_NODE_KEYS, "stdp_f", "rule_offset")
        if name in params
    }


def add_neuron(rng, params: dict, p_add: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_add`, split one active connection through a fresh hidden neuron."""
    k_do, k_pick = randomness.split(rng)
    node, conn, w0 = params["node_mask"], params["conn_mask"], params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    free = node[:h_max] < 0.5
    h = free.int().argmax()
    active = conn > 0.5
    enabled = randomness.bernoulli(k_do, p_add) & free.any() & active.any()
    selected = enabled & (torch.arange(m, device=node.device) == h)
    idx = _pick(k_pick, active)
    dst, src = idx // n_nodes, idx % n_nodes
    edges = torch.stack((idx, h * n_nodes + src, dst * n_nodes + n_in + h))

    # In the linear part of tanh, the two new weights should have the strength of the old link.
    old = w0.flatten().gather(0, idx)
    gain = (old.abs() / W_MAX).clamp_min(0.25)
    weights = torch.stack((torch.zeros_like(old), gain, (old / gain).clamp(-W_MAX, W_MAX)))
    out = {
        **params,
        **_clear_receptors(params, selected),
        "node_mask": torch.where(selected, 1.0, node),
        "conn_mask": _edit_edges(conn, edges, (edges != idx).to(conn.dtype), enabled),
        "w0": _edit_edges(w0, edges, weights, enabled),
        "retain": torch.where(selected, 0.0, params["retain"]),
        "abcde": torch.where(selected, 0.0, params["abcde"]),
        "oja": torch.where(selected, OJA_START, params["oja"]),
    }
    if "log_unit" in out:
        # Mutation can change this value while the slot is unused.
        out["log_unit"] = torch.where(selected, math.log(UNIT_START), out["log_unit"])
    if "layer_w" in out:
        # An unused slot keeps mutating here too, and a deleted neuron leaves its weights behind.
        fresh = torch.eye(m, dtype=out["layer_w"].dtype, device=node.device)
        out["layer_w"] = torch.where(selected | selected[:, None], fresh, out["layer_w"])
    return out


def del_neuron(rng, params: dict, p_del: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_del`, remove a random active hidden neuron and its incident connections."""
    k_do, k_pick = randomness.split(rng)
    node, conn = params["node_mask"], params["conn_mask"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    active = node[:h_max] > 0.5
    h = _pick(k_pick, active)
    row = torch.arange(m, device=node.device) == h
    column = torch.arange(n_nodes, device=node.device) == (n_in + h)
    incident = row[:, None] | column
    remaining = (conn * ~incident).sum()
    enabled = randomness.bernoulli(k_do, p_del) & active.any() & (remaining >= 1.0)
    return {
        **params,
        **_clear_receptors(params, enabled & row),
        "node_mask": torch.where(enabled & row, 0.0, node),
        "conn_mask": torch.where(enabled & incident, 0.0, conn),
        "w0": torch.where(enabled & incident, 0.0, params["w0"]),
    }


def add_retina_channel(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """With probability `p_add`, activate one retinal channel and wire one initial synapse from it."""
    if "ret_mask" not in params:
        return params
    k_do, k_w, k_a, k_b, k_sp, k_dst, k_cw = randomness.split(rng, 7)
    rmask = params["ret_mask"]
    channels = rmask.shape[0]
    free = rmask < 0.5
    channel = free.int().argmax()
    enabled = randomness.bernoulli(k_do, p_add) & free.any()
    selected = enabled & (torch.arange(channels, device=rmask.device) == channel)
    new_col = 0.3 * randomness.normal(k_w, (params["ret_w0"].shape[0], 1))
    src = randomness.randint(k_sp, (), 0, n_spatial) * channels + channel
    dst = _pick(k_dst, params["node_mask"] > 0.5)
    idx = dst * params["conn_mask"].shape[1] + src
    return {
        **params,
        "ret_mask": torch.where(selected, 1.0, rmask),
        "ret_w0": torch.where(selected, new_col, params["ret_w0"]),
        "ret_a": torch.where(selected, 0.3 * randomness.normal(k_a), params["ret_a"]),
        "ret_b": torch.where(selected, 0.3 * randomness.normal(k_b), params["ret_b"]),
        "ret_log_eta": torch.where(selected, math.log(0.2), params["ret_log_eta"]),
        "ret_logit_trace": torch.where(selected, -2.0, params["ret_logit_trace"]),
        "ret_log_decay": torch.where(selected, math.log(0.005), params["ret_log_decay"]),
        "conn_mask": _edit_edges(params["conn_mask"], idx, 1.0, enabled),
        "w0": _edit_edges(params["w0"], idx, NEW_CONN_STD * randomness.normal(k_cw), enabled),
    }


def del_retina_channel(rng, params: dict, p_del: float, n_spatial: int = 54) -> dict:
    """With probability `p_del`, remove one unused active retinal channel unless it is the last."""
    if "ret_mask" not in params:
        return params
    k_do, k_pick = randomness.split(rng)
    rmask = params["ret_mask"]
    active = rmask > 0.5
    channels = rmask.shape[0]
    conn = params["conn_mask"][:, : n_spatial * channels]
    used = (conn.reshape(-1, channels) > 0.5).any(dim=0)
    unused = active & ~used
    channel = _pick(k_pick, unused)
    enabled = randomness.bernoulli(k_do, p_del) & (active.sum() > 1) & unused.any()
    selected = enabled & (torch.arange(channels, device=rmask.device) == channel)
    return {**params, "ret_mask": torch.where(selected, 0.0, rmask)}
