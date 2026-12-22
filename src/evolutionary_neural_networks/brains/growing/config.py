"""Growing-brain config predicates, seeded hash helpers, knockouts, and genome size/mask utilities."""

from __future__ import annotations

import jax.numpy as jnp

from evolutionary_neural_networks.brains.io import N_ACTIONS

NEW_CONN_STD = 0.05  # tiny starting weight when an add-connection mutation activates a synapse
GROW_SAMPLE_FLOOR = 0.05  # added to |activity| when drawing candidates, so quiet nodes can still be picked
UNIT_START = 0.25  # the unit size of each neuron in fresh level genomes (level 1 = weight 0.25)


def _fmix32(h: jnp.ndarray) -> jnp.ndarray:
    """MurmurHash3's 32-bit finalizer: a fast, well-mixed integer hash."""
    h = h ^ (h >> 16)
    h = h * jnp.uint32(0x85EBCA6B)
    h = h ^ (h >> 13)
    h = h * jnp.uint32(0xC2B2AE35)
    return h ^ (h >> 16)


def hash_uniform(bits: jnp.ndarray, index: jnp.ndarray, salt: int) -> jnp.ndarray:
    """Uniform [0, 1) numbers from 2 seeded words `bits` and integer `index` (same inputs give the same numbers).

    The number depends only on the seed words, the salt, and the index, so the dense matrix and a synapse list that
    hash the same `dst * n_nodes + src` index draw the same numbers.
    """
    h = index.astype(jnp.uint32) * jnp.uint32(0x9E3779B1) + bits[0] + jnp.uint32(salt) * jnp.uint32(0x632BE5AB)
    h = _fmix32(_fmix32(h) ^ bits[1])
    return (h >> 8).astype(jnp.float32) * jnp.float32(1.0 / (1 << 24))


def stochastic_round(x: jnp.ndarray, u: jnp.ndarray) -> jnp.ndarray:
    """floor(x + u) for uniform u: rounds to a neighbouring whole number with mean exactly x."""
    return jnp.floor(x + u)


def synapse_count(carry: dict) -> jnp.ndarray:
    """Synapses for the size cost: the sum of |level| for level brains, else the number of active connections."""
    if "level" in carry:
        return jnp.abs(carry["level"].astype(jnp.float32)).sum()
    if "syn_level" in carry:
        return jnp.abs(carry["syn_level"].astype(jnp.float32)).sum()
    return carry["conn_mask"].sum()


# Kinds of input that can each have their own learning rule: far sight, near sight, the aimed cell, body, and neurons.
INPUT_GROUPS = 5
_FAR, _NEAR, _AIM, _BODY, _NEURON = range(INPUT_GROUPS)
_NEAR_CELLS = 27  # the 3x3x3 patch around the body comes first in `BrainObs.spatial`


def input_groups(config) -> jnp.ndarray:
    """The input group of each source node `(n_nodes,)`, in the order that the brain concatenates its inputs."""
    c_ret = config.retina_out_channels
    if config.salience_far_heads or config.salience_near_heads:
        head = 4 + c_ret
        sizes = [(_FAR, config.salience_far_heads * head), (_NEAR, config.salience_near_heads * head), (_AIM, c_ret)]
    else:
        width = c_ret if config.retina else config.spatial_channels
        near = min(_NEAR_CELLS, config.spatial_cells)
        sizes = [(_NEAR, near * width), (_FAR, (config.spatial_cells - near) * width)]
    sizes += [(_BODY, config.scalar_inputs), (_NEURON, config.hidden_max + config.n_outputs)]
    return jnp.concatenate([jnp.full((size,), group, jnp.int32) for group, size in sizes])


def add_input_rules(genomes: dict) -> dict:
    """Give one genome or a batch zero rule offsets, so that it learns exactly as before until mutation moves them."""
    if "rule_offset" in genomes:
        return genomes
    *batch, m = jnp.shape(genomes["node_mask"])
    return {**genomes, "rule_offset": jnp.zeros((*batch, INPUT_GROUPS, 5, m), jnp.float32)}


_HORMONE_NODE_KEYS = (
    "hormone_emit",
    "hormone_rec_gain",
    "hormone_rec_bias",
    "hormone_rec_plast",
    "hormone_rec_phasic_plast",
    "hormone_rec_phasic_bias",
)
_HORMONE_CHAN_KEYS = ("hormone_logit_decay", "hormone_m_emit", "hormone_rec_eta", "hormone_rec_noise")
_HORMONE_ZERO_KEYS = (
    "hormone_emit",
    "hormone_m_emit",
    "hormone_rec_gain",
    "hormone_rec_bias",
    "hormone_rec_plast",
    "hormone_rec_phasic_plast",
    "hormone_rec_phasic_bias",
    "hormone_rec_eta",
    "hormone_rec_noise",
)
HORMONE_WEIGHT_THRESH = 0.05


def hormone_weight_count(
    params: dict,
    node_mask: jnp.ndarray | None = None,
    *,
    thresh: float = HORMONE_WEIGHT_THRESH,
) -> jnp.ndarray:
    """Count of active hormone emission/receptor weights (`|w| > thresh` on active nodes) for fair size costing."""
    if "hormone_emit" not in params:
        nm = params["node_mask"] if node_mask is None else node_mask
        return jnp.zeros(nm.shape[:-1], jnp.float32)
    nm = (params["node_mask"] if node_mask is None else node_mask) > 0.5
    total = jnp.zeros(nm.shape[:-1], jnp.float32)
    for hk in _HORMONE_NODE_KEYS:
        if hk in params:
            act = (jnp.abs(params[hk]) > thresh) & nm[..., None, :]
            total = total + act.sum(axis=(-2, -1)).astype(jnp.float32)
    for hk in ("hormone_m_emit", "hormone_rec_eta", "hormone_rec_noise"):
        if hk in params:
            total = total + (jnp.abs(params[hk]) > thresh).sum(axis=-1).astype(jnp.float32)
    return total


def _input_source_mask(
    n_in: int, ret_mask: jnp.ndarray | None = None, n_spatial: int = 54, dtype=jnp.float32
) -> jnp.ndarray:
    """Return `(..., n_in)` active-input mask; inactive retinal channels read 0 across all spatial cells."""
    if ret_mask is None:
        return jnp.ones((n_in,), dtype)
    c_ret = int(ret_mask.shape[-1])
    n_sp_in = n_spatial * c_ret
    n_scalar = n_in - n_sp_in
    active = (ret_mask > 0.5).astype(dtype)
    sp = jnp.broadcast_to(active[..., None, :], (*active.shape[:-1], n_spatial, c_ret)).reshape(
        (*active.shape[:-1], n_sp_in)
    )
    sc = jnp.ones((*active.shape[:-1], n_scalar), dtype)
    return jnp.concatenate([sp, sc], axis=-1)


def _valid_pair_mask(
    node_mask: jnp.ndarray, n_in: int, ret_mask: jnp.ndarray | None = None, n_spatial: int = 54
) -> jnp.ndarray:
    """Boolean-like float mask `(M, N_in + M)` of pairs `(dst, src)` where both endpoints are active."""
    in_mask = _input_source_mask(n_in, ret_mask=ret_mask, n_spatial=n_spatial, dtype=node_mask.dtype)
    src_mask = jnp.concatenate([in_mask, node_mask])
    return (node_mask[:, None] > 0.5) & (src_mask[None, :] > 0.5)


def pc_off(params: dict) -> dict:
    """The genome (or batch) with ADR 0004 predictive coding and homeostasis disabled (causal knockout)."""
    out = dict(params)
    for k in ("pc_log_eta_p", "pc_log_eta_f", "pc_log_eta_q", "pc_log_decay", "pc_log_homeo"):
        if k in out:
            out[k] = jnp.full_like(out[k], -jnp.inf)
    return out


def retina_off(params: dict) -> dict:
    """The genome (or batch) with online retinal plasticity and decay disabled (ret_w stays frozen at ret_w0)."""
    out = dict(params)
    for k in ("ret_log_eta", "ret_log_decay"):
        if k in out:
            out[k] = jnp.full_like(out[k], -jnp.inf)
    return out


def learning_off(params: dict) -> dict:
    """The genome (or batch) with all plasticity, decay, lifetime growth/pruning, retina, PC, hormones, and STDP off.

    Exploration noise (`log_noise`) stays inherited because noise is not learning. Starting weights, fixed
    retinal encoder weights, structural masks, and recurrent retention stay intact.
    """
    out = {
        **params,
        "log_eta": jnp.full_like(params["log_eta"], -jnp.inf),
        "log_decay": jnp.full_like(params["log_decay"], -jnp.inf),
    }
    if "log_theta_grow" in out:
        out["log_theta_grow"] = jnp.full_like(out["log_theta_grow"], jnp.inf)
    if "log_prune_thresh" in out:
        out["log_prune_thresh"] = jnp.full_like(out["log_prune_thresh"], -jnp.inf)
    return stdp_off(hormones_off(retina_off(pc_off(out))))


def hormones_off(params: dict) -> dict:
    """The genome (or batch) with all evolved hormone emission and receptor weights zeroed (causal ablation)."""
    out = dict(params)
    for k in _HORMONE_ZERO_KEYS:
        if k in out:
            out[k] = jnp.zeros_like(out[k])
    return out


def phasic_off(params: dict) -> dict:
    """The genome (or batch) with phasic surprise hormone receptors zeroed while tonic hormones stay live."""
    out = dict(params)
    for k in ("hormone_rec_phasic_plast", "hormone_rec_phasic_bias"):
        if k in out:
            out[k] = jnp.zeros_like(out[k])
    return out


def stdp_off(params: dict) -> dict:
    """The genome (or batch) with the local differential Hebbian / STDP trace term (`stdp_f`) zeroed."""
    out = dict(params)
    if "stdp_f" in out:
        out["stdp_f"] = jnp.zeros_like(out["stdp_f"])
    return out


def upgrade_genome(params: dict) -> dict:
    """Adds Stage 3 lifetime growth/pruning genes (disabled) to older Stage 2 `growing` genomes if missing."""
    out = dict(params)
    batch = jnp.shape(params["log_eta"])
    if "log_theta_grow" not in out:
        out["log_theta_grow"] = jnp.full(batch, jnp.inf, jnp.float32)
        out["logit_grow_decay"] = jnp.full(batch, 2.0, jnp.float32)
        out["log_prune_thresh"] = jnp.full(batch, -jnp.inf, jnp.float32)
        out["log_prune_steps"] = jnp.full(batch, jnp.log(40.0), jnp.float32)
    return out


def network_size(params: dict, n_out: int = N_ACTIONS) -> tuple[jnp.ndarray, jnp.ndarray]:
    """(active_connections, active_hidden_neurons) for a single genome or a batch (leading axis)."""
    h_max = params["node_mask"].shape[-1] - n_out
    n_in = params["conn_mask"].shape[-1] - params["node_mask"].shape[-1]
    node = (params["node_mask"] > 0.5).astype(jnp.float32)
    src = jnp.concatenate([jnp.ones((*node.shape[:-1], n_in), jnp.float32), node], axis=-1)
    eff_conn = (params["conn_mask"] > 0.5).astype(jnp.float32) * node[..., :, None] * src[..., None, :]
    conns = eff_conn.sum(axis=(-2, -1))
    hidden = node[..., :h_max].sum(axis=-1)
    return conns, hidden


def enforce_masks(params: dict, n_out: int = N_ACTIONS, n_spatial: int = 54) -> dict:
    """Projects `node_mask`, `ret_mask`, and `conn_mask` to valid binary `{0, 1}` masks with outputs active."""
    h_max = params["node_mask"].shape[-1] - n_out
    n_in = params["conn_mask"].shape[-1] - params["node_mask"].shape[-1]
    node = (params["node_mask"] > 0.5).astype(jnp.float32)
    node = node.at[..., h_max:].set(1.0)
    ret = (params["ret_mask"] > 0.5).astype(jnp.float32) if "ret_mask" in params else None
    in_mask = _input_source_mask(n_in, ret_mask=ret, n_spatial=n_spatial, dtype=jnp.float32)
    if in_mask.ndim == 1 and node.ndim > 1:
        in_mask = jnp.broadcast_to(in_mask, (*node.shape[:-1], n_in))
    src = jnp.concatenate([in_mask, node], axis=-1)
    conn = ((params["conn_mask"] > 0.5) & (node[..., :, None] > 0.5) & (src[..., None, :] > 0.5)).astype(jnp.float32)
    out = {**params, "node_mask": node, "conn_mask": conn}
    if ret is not None:
        out["ret_mask"] = ret
    return out
