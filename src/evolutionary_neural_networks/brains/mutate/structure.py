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
    feedback_start,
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
    conn = params["conn_mask"]
    eligible = _valid_pair_mask(params, n_spatial=n_spatial) & (conn < 0.5)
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


def _duplicate_state(params, key, selected, h_max):
    """Copy a wired memory or seed the first memory from an output, splitting its feedback equally."""
    node, conn = params["node_mask"], params["conn_mask"]
    wired = (node > 0.5) & (conn > 0.5).any(dim=1)
    slots = torch.arange(node.numel(), device=node.device)
    memories = wired & (slots < h_max)
    donor = _pick(key, torch.where(memories.any(), memories, wired))
    selected = selected & wired.any()
    out = {**params, **_clear_receptors(params, selected)}
    out["node_mask"] = torch.where(selected, 1.0, node)
    retain = torch.where(slots < h_max, params["retain"], 0.0)
    out["retain"] = torch.where(selected, retain.gather(0, donor), params["retain"])
    for name in ("abcde", "oja", "log_unit"):
        if name in params:
            gene = params[name]
            out[name] = torch.where(selected, gene.index_select(-1, donor), gene)

    links = conn.index_select(0, donor)
    weights = params["w0"].index_select(0, donor) * links
    projection = params["input_w"]
    start = feedback_start(params)
    end = start + node.numel()
    sensory, feedback, camera = projection[:, :start], projection[:, start:end], projection[:, end:]
    half = feedback.index_select(1, donor) * 0.5
    feedback = torch.where(selected.any() & (slots == donor), half, feedback)

    seed = (torch.arange(conn.shape[1], device=node.device) == links.argmax()).to(weights.dtype) * NEW_CONN_STD
    incoming = torch.where(weights.any(), weights, seed)
    outgoing = torch.where(half.any(), half, seed[:, None])
    out["conn_mask"] = torch.where(selected[:, None], links, conn)
    out["w0"] = torch.where(selected[:, None], incoming, params["w0"])
    out["input_w"] = torch.cat([sensory, torch.where(selected, outgoing, feedback), camera], dim=1)
    return out


def add_neuron(rng, params: dict, p_add: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_add`, duplicate a projected state or split a direct connection."""
    k_do, k_pick = randomness.split(rng)
    node, conn, w0 = params["node_mask"], params["conn_mask"], params["w0"]
    m, n_nodes = conn.shape
    h_max = m - n_out
    if h_max <= 0:
        return params
    free = node[:h_max] < 0.5
    h = free.int().argmax()
    active = conn > 0.5
    enabled = randomness.bernoulli(k_do, p_add) & free.any() & active.any()
    selected = enabled & (torch.arange(m, device=node.device) == h)
    if "input_w" in params:
        return _duplicate_state(params, k_pick, selected, h_max)
    n_in = n_nodes - m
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
    h_max = m - n_out
    if h_max <= 0:
        return params
    active = node[:h_max] > 0.5
    h = _pick(k_pick, active)
    row = torch.arange(m, device=node.device) == h
    incident = row[:, None]
    if "input_w" not in params:
        n_in = n_nodes - m
        incident = incident | (torch.arange(n_nodes, device=node.device) == (n_in + h))
    remaining = (conn * ~incident).sum()
    enabled = randomness.bernoulli(k_do, p_del) & active.any() & (remaining >= 1.0)
    out = {
        **params,
        **_clear_receptors(params, enabled & row),
        "node_mask": torch.where(enabled & row, 0.0, node),
        "conn_mask": torch.where(enabled & incident, 0.0, conn),
        "w0": torch.where(enabled & incident, 0.0, params["w0"]),
    }
    if "input_w" in params:
        projection = params["input_w"]
        column = torch.arange(projection.shape[1], device=node.device) == (feedback_start(params) + h)
        out["input_w"] = torch.where(enabled & column, 0.0, projection)
    return out


def add_retina_channel(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """Activate a retinal channel and wire one initial synapse when inputs feed the plastic weights directly."""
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
    out = {
        **params,
        "ret_mask": torch.where(selected, 1.0, rmask),
        "ret_w0": torch.where(selected, new_col, params["ret_w0"]),
        "ret_a": torch.where(selected, 0.3 * randomness.normal(k_a), params["ret_a"]),
        "ret_b": torch.where(selected, 0.3 * randomness.normal(k_b), params["ret_b"]),
        "ret_log_eta": torch.where(selected, math.log(0.2), params["ret_log_eta"]),
        "ret_logit_trace": torch.where(selected, -2.0, params["ret_logit_trace"]),
        "ret_log_decay": torch.where(selected, math.log(0.005), params["ret_log_decay"]),
    }
    if "input_w" in params:
        return out
    src = randomness.randint(k_sp, (), 0, n_spatial) * channels + channel
    dst = _pick(k_dst, params["node_mask"] > 0.5)
    idx = dst * params["conn_mask"].shape[1] + src
    return {
        **out,
        "conn_mask": _edit_edges(params["conn_mask"], idx, 1.0, enabled),
        "w0": _edit_edges(params["w0"], idx, NEW_CONN_STD * randomness.normal(k_cw), enabled),
    }


def del_retina_channel(rng, params: dict, p_del: float, n_spatial: int = 54) -> dict:
    """Remove an active retinal channel unless it is the last or a direct synapse still uses it."""
    if "ret_mask" not in params:
        return params
    k_do, k_pick = randomness.split(rng)
    rmask = params["ret_mask"]
    active = rmask > 0.5
    channels = rmask.shape[0]
    eligible = active
    if "input_w" not in params:
        conn = params["conn_mask"][:, : n_spatial * channels]
        eligible = active & ~(conn.reshape(-1, channels) > 0.5).any(dim=0)
    channel = _pick(k_pick, eligible)
    enabled = randomness.bernoulli(k_do, p_del) & (active.sum() > 1) & eligible.any()
    selected = enabled & (torch.arange(channels, device=rmask.device) == channel)
    return {**params, "ret_mask": torch.where(selected, 0.0, rmask)}
