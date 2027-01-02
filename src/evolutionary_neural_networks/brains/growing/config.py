"""Growing-brain config predicates, seeded hash helpers, knockouts, and genome size/mask utilities."""

from __future__ import annotations

import math
import operator
from dataclasses import replace

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.temporal import td_off
from evolutionary_neural_networks.brains.io import CAMERA_FILTERS, CAMERA_INPUTS, GRID_INPUTS, N_ACTIONS, BrainConfig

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


# Kinds of input that can each have their own learning rule: far sight, near sight, the front cell, body, and neurons.
INPUT_GROUPS = 5
_FAR, _NEAR, _AIM, _BODY, _NEURON = range(INPUT_GROUPS)
_NEAR_CELLS = 27  # the 3x3x3 patch around the body comes first in `BrainObs.spatial`


def input_groups(config, *, device=None) -> torch.Tensor:
    """The input group of each raw input and state slot, before any projection."""
    c_ret = config.retina_out_channels
    if config.salience_far_heads or config.salience_near_heads:
        head = 4 + c_ret
        sizes = [(_FAR, config.salience_far_heads * head), (_NEAR, config.salience_near_heads * head), (_AIM, c_ret)]
    else:
        width = c_ret if config.retina else config.spatial_channels
        near = min(_NEAR_CELLS, config.spatial_cells)
        sizes = [(_NEAR, near * width), (_FAR, (config.spatial_cells - near) * width)]
    if config.camera_grid:
        sizes.insert(0, (_FAR, config.grid_inputs))
    sizes += [(_BODY, config.scalar_inputs), (_NEURON, config.hidden_max + config.n_outputs)]
    if config.camera:
        sizes.append((_FAR, CAMERA_INPUTS))
    return torch.cat([torch.full((size,), group, dtype=torch.int32, device=device) for group, size in sizes])


def add_input_rules(genomes: dict) -> dict:
    """Give one genome or a batch zero rule offsets, so that it learns exactly as before until mutation moves them."""
    if "rule_offset" in genomes:
        return genomes
    *batch, m = genomes["node_mask"].shape
    return {**genomes, "rule_offset": genomes["node_mask"].new_zeros((*batch, INPUT_GROUPS, 5, m), dtype=torch.float32)}


def initial_camera_filters(key, batch=()):
    """Start with different color and depth preferences and zero bias."""
    weights = randomness.normal(randomness.fold_in(key, 305), (*batch, CAMERA_FILTERS, 4)) * 0.5
    return torch.nn.functional.pad(weights, (0, 1))


def add_camera_grid(genomes: dict) -> dict:
    """Give an existing camera new spatial inputs with zero initial influence on the policy."""
    return {**genomes, "input_w": torch.nn.functional.pad(genomes["input_w"], (GRID_INPUTS, 0))}


def feedback_start(genome: dict) -> int:
    """Locate the recurrent block between local senses and optional camera columns."""
    camera = CAMERA_INPUTS if "camera_filters" in genome else 0
    return genome["input_w"].shape[-1] - genome["node_mask"].shape[-1] - camera


def layer_capacity(genomes: dict) -> int:
    """Count reserved square matrices, independently of the input projection."""
    return genomes["layer_gate"].shape[-1] if "layer_gate" in genomes else 0


def active_layers(genome: dict) -> torch.Tensor:
    """Select inherited square layers for one genome or a batch. Older genomes use their full capacity."""
    gates = genome["layer_gate"]
    if "layer_count" not in genome:
        return torch.ones_like(gates, dtype=torch.bool)
    index = torch.arange(gates.shape[-1], device=gates.device)
    return index < genome["layer_count"][..., None]


def set_layer_count(genomes: dict, count: torch.Tensor) -> dict:
    """Keep only layers active at both depths. New and unused slots start as closed identities."""
    gates, weights = genomes["layer_gate"], genomes["layer_w"]
    count = count.to(device=gates.device, dtype=torch.int64).expand(gates.shape[:-1])
    shared = torch.minimum(genomes.get("layer_count", count), count)
    keep = active_layers({**genomes, "layer_count": shared})
    eye = torch.eye(weights.shape[-1], dtype=weights.dtype, device=weights.device)
    return {
        **genomes,
        "layer_count": count,
        "layer_gate": gates.masked_fill(~keep, 0.0),
        "layer_w": torch.where(keep[..., None, None], weights, eye),
    }


def add_residual_layers(genomes: dict, depth: int, *, reserve: bool = False) -> dict:
    """Append closed identity layers. Reserving storage leaves each genome's inherited depth unchanged."""
    capacity = layer_capacity(genomes)
    new = depth - capacity
    if new < 0:
        raise ValueError(f"the genome has {capacity} hidden layers, and --hidden-layers cannot remove any")
    if not depth or (not new and "layer_count" in genomes):
        return genomes
    node = genomes["node_mask"]
    *batch, width = node.shape
    count = genomes.get("layer_count")
    if count is None:
        count = node.new_full(batch, capacity, dtype=torch.int64)
    out = {**genomes, "layer_count": count}
    if not new:
        return out
    if "layer_gate" in genomes:
        gate, weights = genomes["layer_gate"], genomes["layer_w"]
        width = weights.shape[-1]
    else:
        gate = node.new_zeros((*batch, 0), dtype=torch.float32)
        weights = gate.new_zeros((*batch, 0, width, width))
    eye = torch.eye(width, dtype=gate.dtype, device=gate.device).expand(*batch, new, width, width)
    out["layer_gate"] = torch.cat((gate, gate.new_zeros((*batch, new))), dim=-1)
    out["layer_w"] = torch.cat((weights, eye), dim=-3)
    return out if reserve else set_layer_count(out, count + new)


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


def _source_mask(
    nodes: torch.Tensor,
    n_sources: int,
    *,
    projected: bool,
    ret_mask: torch.Tensor | None = None,
    n_spatial: int = 54,
) -> torch.Tensor:
    """Each projected feature mixes already masked inputs. Direct sources still need their individual masks."""
    *batch, m = nodes.shape
    if projected:
        return nodes.new_ones((*batch, n_sources))
    n_in = n_sources - m
    if ret_mask is None:
        return torch.cat((nodes.new_ones((*batch, n_in)), nodes), dim=-1)
    channels = ret_mask.shape[-1]
    spatial = (ret_mask > 0.5)[..., None, :].expand(*batch, n_spatial, channels).flatten(-2)
    scalars = nodes.new_ones((*batch, n_in - n_spatial * channels))
    return torch.cat((spatial, scalars, nodes), dim=-1)


def _valid_pair_mask(
    params: dict, n_spatial: int = 54, *, nodes: torch.Tensor | None = None, projected: bool | None = None
) -> torch.Tensor:
    """Keep plastic links with active endpoints, using the current node state when supplied."""
    if nodes is None:
        nodes = params["node_mask"] > 0.5
    sources = _source_mask(
        nodes,
        params["conn_mask"].shape[-1],
        projected="input_w" in params if projected is None else projected,
        ret_mask=params.get("ret_mask"),
        n_spatial=n_spatial,
    )
    return nodes[..., :, None] & sources[..., None, :]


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
    return td_off(stdp_off(hormones_off(retina_off(pc_off(out)))))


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
        residual_layers=layer_capacity(params),
        projection_width=params["input_w"].shape[-2] if "input_w" in params else 0,
        camera="camera_filters" in params,
        camera_grid=config.camera_grid and "camera_filters" in params,
        td_value="td_w0" in params,
    )


def network_size(params: dict, n_out: int = N_ACTIONS) -> tuple[torch.Tensor, torch.Tensor]:
    """Count active connections and hidden neurons for a single genome or a batch."""
    node = torch.as_tensor(params["node_mask"]) > 0.5
    conn = torch.as_tensor(params["conn_mask"]) > 0.5
    h_max = node.shape[-1] - operator.index(n_out)
    src = _source_mask(node, conn.shape[-1], projected="input_w" in params)
    links = conn & node[..., :, None] & src[..., None, :]
    return links.sum(dim=(-2, -1), dtype=torch.float32), node[..., :h_max].sum(dim=-1, dtype=torch.float32)


def enforce_masks(params: dict, n_out: int = N_ACTIONS, n_spatial: int = 54) -> dict:
    """Projects `node_mask`, `ret_mask`, and `conn_mask` to valid binary `{0, 1}` masks with outputs active."""
    h_max = params["node_mask"].shape[-1] - n_out
    node = params["node_mask"] > 0.5
    node[..., h_max:] = True
    valid = _valid_pair_mask(params, n_spatial, nodes=node)
    conn = ((params["conn_mask"] > 0.5) & valid).float()
    out = {**params, "node_mask": node.float(), "conn_mask": conn}
    if "ret_mask" in params:
        out["ret_mask"] = (params["ret_mask"] > 0.5).float()
    return out
