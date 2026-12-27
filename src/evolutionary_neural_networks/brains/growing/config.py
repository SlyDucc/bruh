"""Growing-brain config predicates, seeded hash helpers, knockouts, and genome size/mask utilities."""

from __future__ import annotations

import math
import operator
from dataclasses import replace

import torch

from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig

NEW_CONN_STD = 0.05  # tiny starting weight when an add-connection mutation activates a synapse
GROW_SAMPLE_FLOOR = 0.05  # added to |activity| when drawing candidates, so quiet nodes can still be picked
UNIT_START = 0.25  # the unit size of each neuron in fresh level genomes (level 1 = weight 0.25)


def _fmix32(h: torch.Tensor) -> torch.Tensor:
    """MurmurHash3's 32-bit finalizer: a fast, well-mixed integer hash."""
    h = h.long() & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def hash_uniform(bits: torch.Tensor, index: torch.Tensor, salt: int) -> torch.Tensor:
    """Uniform [0, 1) numbers from 2 seeded words `bits` and integer `index` (same inputs give the same numbers).

    The number depends only on the seed words, the salt, and the index, so the dense matrix and a synapse list that
    hash the same `dst * n_nodes + src` index draw the same numbers.
    """
    # Inductor can fuse an arange into a signed 32-bit index. Keep the same low bits with a signed multiplier.
    h = index.long() * (0x9E3779B1 - 2**32) + bits[0] + salt * 0x632BE5AB
    h = _fmix32(_fmix32(h) ^ bits[1])
    return (h >> 8).float() * (2.0**-24)


def stochastic_round(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """floor(x + u) for uniform u: rounds to a neighbouring whole number with mean exactly x."""
    return torch.floor(x + u)


# Kinds of input that can each have their own learning rule: far sight, near sight, the aimed cell, body, and neurons.
INPUT_GROUPS = 5
_FAR, _NEAR, _AIM, _BODY, _NEURON = range(INPUT_GROUPS)
_NEAR_CELLS = 27  # the 3x3x3 patch around the body comes first in `BrainObs.spatial`


def input_groups(config, *, device=None) -> torch.Tensor:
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
    return torch.cat([torch.full((size,), group, dtype=torch.int32, device=device) for group, size in sizes])


def add_input_rules(genomes: dict) -> dict:
    """Give one genome or a batch zero rule offsets, so that it learns exactly as before until mutation moves them."""
    if "rule_offset" in genomes:
        return genomes
    *batch, m = genomes["node_mask"].shape
    return {**genomes, "rule_offset": genomes["node_mask"].new_zeros((*batch, INPUT_GROUPS, 5, m), dtype=torch.float32)}


def add_residual_layers(genomes: dict, depth: int) -> dict:
    """Append closed identity layers to one genome or a batch, so that its actions stay the same until mutation."""
    *batch, m = genomes["node_mask"].shape
    gate = genomes.get("layer_gate", genomes["node_mask"].new_zeros((*batch, 0), dtype=torch.float32))
    new = depth - gate.shape[-1]
    if new < 0:
        raise ValueError(f"the genome has {gate.shape[-1]} residual layers, and --residual-layers cannot remove any")
    if not new:
        return genomes
    weights = genomes.get("layer_w", gate.new_zeros((*batch, 0, m, m)))
    eye = torch.eye(m, dtype=gate.dtype, device=gate.device).expand(*batch, new, m, m)
    return {
        **genomes,
        "layer_gate": torch.cat((gate, gate.new_zeros((*batch, new))), dim=-1),
        "layer_w": torch.cat((weights, eye), dim=-3),
    }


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


def _input_source_mask(
    n_in: int, ret_mask: torch.Tensor | None = None, n_spatial: int = 54, dtype=torch.float32, *, device=None
) -> torch.Tensor:
    """Return `(..., n_in)` active-input mask; inactive retinal channels read 0 across all spatial cells."""
    if ret_mask is None:
        return torch.ones((n_in,), dtype=dtype, device=device)
    c_ret = int(ret_mask.shape[-1])
    n_sp_in = n_spatial * c_ret
    n_scalar = n_in - n_sp_in
    active = (ret_mask > 0.5).to(dtype)
    sp = torch.broadcast_to(active[..., None, :], (*active.shape[:-1], n_spatial, c_ret)).reshape(
        (*active.shape[:-1], n_sp_in)
    )
    sc = active.new_ones((*active.shape[:-1], n_scalar))
    return torch.cat([sp, sc], dim=-1)


def _valid_pair_mask(
    node_mask: torch.Tensor, n_in: int, ret_mask: torch.Tensor | None = None, n_spatial: int = 54
) -> torch.Tensor:
    """Boolean mask `(M, N_in + M)` of pairs `(dst, src)` where both endpoints are active."""
    in_mask = _input_source_mask(
        n_in, ret_mask=ret_mask, n_spatial=n_spatial, dtype=node_mask.dtype, device=node_mask.device
    )
    src_mask = torch.cat([in_mask, node_mask])
    return (node_mask[:, None] > 0.5) & (src_mask[None, :] > 0.5)


def pc_off(params: dict) -> dict:
    """The genome (or batch) with ADR 0004 predictive coding and homeostasis disabled (causal knockout)."""
    out = dict(params)
    for k in ("pc_log_eta_p", "pc_log_eta_f", "pc_log_eta_q", "pc_log_decay", "pc_log_homeo"):
        if k in out:
            out[k] = torch.full_like(out[k], -torch.inf)
    return out


def retina_off(params: dict) -> dict:
    """The genome (or batch) with online retinal plasticity and decay disabled (ret_w stays frozen at ret_w0)."""
    out = dict(params)
    for k in ("ret_log_eta", "ret_log_decay"):
        if k in out:
            out[k] = torch.full_like(out[k], -torch.inf)
    return out


def learning_off(params: dict) -> dict:
    """The genome (or batch) with all plasticity, decay, lifetime growth/pruning, retina, PC, hormones, and STDP off.

    Exploration noise (`log_noise`) stays inherited because noise is not learning. Starting weights, fixed
    retinal encoder weights, structural masks, and recurrent retention stay intact.
    """
    out = {
        **params,
        "log_eta": torch.full_like(params["log_eta"], -torch.inf),
        "log_decay": torch.full_like(params["log_decay"], -torch.inf),
    }
    if "log_theta_grow" in out:
        out["log_theta_grow"] = torch.full_like(out["log_theta_grow"], torch.inf)
    if "log_prune_thresh" in out:
        out["log_prune_thresh"] = torch.full_like(out["log_prune_thresh"], -torch.inf)
    return stdp_off(hormones_off(retina_off(pc_off(out))))


def hormones_off(params: dict) -> dict:
    """The genome (or batch) with all evolved hormone emission and receptor weights zeroed (causal ablation)."""
    out = dict(params)
    for k in _HORMONE_ZERO_KEYS:
        if k in out:
            out[k] = torch.zeros_like(out[k])
    return out


def phasic_off(params: dict) -> dict:
    """The genome (or batch) with phasic surprise hormone receptors zeroed while tonic hormones stay live."""
    out = dict(params)
    for k in ("hormone_rec_phasic_plast", "hormone_rec_phasic_bias"):
        if k in out:
            out[k] = torch.zeros_like(out[k])
    return out


def stdp_off(params: dict) -> dict:
    """The genome (or batch) with the local differential Hebbian / STDP trace term (`stdp_f`) zeroed."""
    out = dict(params)
    if "stdp_f" in out:
        out["stdp_f"] = torch.zeros_like(out["stdp_f"])
    return out


def upgrade_genome(params: dict) -> dict:
    """Adds Stage 3 lifetime growth/pruning genes (disabled) to older Stage 2 `growing` genomes if missing."""
    out = dict(params)
    eta = params["log_eta"]
    if "log_theta_grow" not in out:
        out["log_theta_grow"] = torch.full_like(eta, torch.inf, dtype=torch.float32)
        out["logit_grow_decay"] = torch.full_like(eta, 2.0, dtype=torch.float32)
        out["log_prune_thresh"] = torch.full_like(eta, -torch.inf, dtype=torch.float32)
        out["log_prune_steps"] = torch.full_like(eta, math.log(40.0), dtype=torch.float32)
    return out


def config_for_genome(config: BrainConfig, params: dict) -> BrainConfig:
    """Recover a growing genome's dimensions when it comes from a different generation."""
    return replace(
        config,
        hidden_max=params["node_mask"].shape[-1] - config.n_outputs,
        residual_layers=params["layer_gate"].shape[-1] if "layer_gate" in params else 0,
    )


def network_size(params: dict, n_out: int = N_ACTIONS) -> tuple[torch.Tensor, torch.Tensor]:
    """Count active connections and hidden neurons for a single genome or a batch."""
    node = torch.as_tensor(params["node_mask"]) > 0.5
    conn = torch.as_tensor(params["conn_mask"]) > 0.5
    h_max = node.shape[-1] - operator.index(n_out)
    n_in = conn.shape[-1] - node.shape[-1]
    src = torch.cat([node.new_ones((*node.shape[:-1], n_in)), node], dim=-1)
    links = conn & node[..., :, None] & src[..., None, :]
    return links.sum(dim=(-2, -1), dtype=torch.float32), node[..., :h_max].sum(dim=-1, dtype=torch.float32)


def enforce_masks(params: dict, n_out: int = N_ACTIONS, n_spatial: int = 54) -> dict:
    """Projects `node_mask`, `ret_mask`, and `conn_mask` to valid binary `{0, 1}` masks with outputs active."""
    h_max = params["node_mask"].shape[-1] - n_out
    n_in = params["conn_mask"].shape[-1] - params["node_mask"].shape[-1]
    node = (params["node_mask"] > 0.5).float()
    node[..., h_max:] = 1.0
    ret = (params["ret_mask"] > 0.5).float() if "ret_mask" in params else None
    in_mask = _input_source_mask(n_in, ret_mask=ret, n_spatial=n_spatial, device=node.device)
    if in_mask.ndim == 1 and node.ndim > 1:
        in_mask = torch.broadcast_to(in_mask, (*node.shape[:-1], n_in))
    src = torch.cat([in_mask, node], dim=-1)
    conn = ((params["conn_mask"] > 0.5) & (node[..., :, None] > 0.5) & (src[..., None, :] > 0.5)).float()
    out = {**params, "node_mask": node, "conn_mask": conn}
    if ret is not None:
        out["ret_mask"] = ret
    return out
