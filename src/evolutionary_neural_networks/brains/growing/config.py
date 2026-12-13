"""Growing-brain config predicates, seeded hash helpers, knockouts, and genome size/mask utilities."""

from __future__ import annotations

import jax.numpy as jnp

from evolutionary_neural_networks.brains.io import N_ACTIONS

NEW_CONN_STD = 0.05  # tiny starting weight when an add-connection mutation activates a synapse
DEFAULT_HIDDEN_MAX = 64
DEFAULT_INIT_CONNS = 8


def growing_n_outputs(config: dict) -> int:
    """The number of matter output logits (`BRAIN_N_OUTPUTS`), read from the config."""
    return int(config["BRAIN_N_OUTPUTS"])


def growing_n_hormones(config: dict) -> int:
    """Number of unlabeled evolved slow hormone channels (`GROW_HORMONES`, default 0 = off)."""
    k = int(config.get("GROW_HORMONES", 0))
    if k < 0:
        raise ValueError(f"GROW_HORMONES must be 0 or more, not {k}")
    return k


def predictive_enabled(config: dict) -> bool:
    """Whether ADR 0004 local predictive coding (P, Q loop alignment, homeostasis) is enabled on `GrowingBrain`."""
    return bool(config.get("GROW_PREDICTIVE", False))


def hormones_phasic_enabled(config: dict) -> bool:
    """Whether phasic surprise receptors (`release - tonic`) are enabled on `GrowingBrain` hormone channels."""
    return bool(config.get("GROW_HORMONES_PHASIC", False)) and growing_n_hormones(config) > 0


def stdp_enabled(config: dict) -> bool:
    """Whether local differential Hebbian / STDP (`(post_t - post_{t-1}) * pre_j`) is enabled in the trace."""
    return bool(config.get("GROW_STDP", False))


def lifetime_rigl_enabled(config: dict) -> bool:
    """Whether synapses can sprout and prune during life (Stage 3). False drops `grow_score` and `prune_age`."""
    return bool(config.get("GROW_LIFETIME_RIGL", True))


def synapse_levels(config: dict) -> int:
    """K > 0: each connection is a whole level in [-K, K] times its target neuron's unit; 0: float weights."""
    return int(config.get("GROW_SYNAPSE_LEVELS", 0))


def synapse_slots(config: dict) -> int:
    """S > 0: a level brain keeps up to S synapses in a list (source, target, level, trace); 0: full matrices."""
    return int(config.get("GROW_SYNAPSE_SLOTS", 0))


def grow_candidates(config: dict) -> int:
    """The number of candidate connections a list brain with lifetime growth scores at a time."""
    return int(config.get("GROW_CANDIDATES", 32))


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


def retina_enabled(config: dict) -> bool:
    """Whether the evolved 2D plastic retinal filter `(c_cell, c_ret)` is enabled on `GrowingBrain`."""
    return bool(config.get("GROW_RETINA", False))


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


def _valid_pair_mask(node_mask: jnp.ndarray, n_in: int) -> jnp.ndarray:
    """Boolean-like float mask `(M, N_in + M)` of pairs `(dst, src)` where both endpoints are active."""
    src_mask = jnp.concatenate([jnp.ones((n_in,), node_mask.dtype), node_mask])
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


def enforce_masks(params: dict, n_out: int = N_ACTIONS) -> dict:
    """Projects `node_mask` and `conn_mask` to valid binary `{0, 1}` masks with outputs active."""
    h_max = params["node_mask"].shape[-1] - n_out
    n_in = params["conn_mask"].shape[-1] - params["node_mask"].shape[-1]
    node = (params["node_mask"] > 0.5).astype(jnp.float32)
    node = node.at[..., h_max:].set(1.0)
    src = jnp.concatenate([jnp.ones((*node.shape[:-1], n_in), jnp.float32), node], axis=-1)
    conn = ((params["conn_mask"] > 0.5) & (node[..., :, None] > 0.5) & (src[..., None, :] > 0.5)).astype(jnp.float32)
    return {**params, "node_mask": node, "conn_mask": conn}
