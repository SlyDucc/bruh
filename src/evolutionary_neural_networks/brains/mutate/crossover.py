"""Neuron-atomic crossover of two `GrowingBrain` genomes, and the hook that evolution calls."""

from __future__ import annotations

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.config import (
    _HORMONE_CHAN_KEYS,
    _HORMONE_NODE_KEYS,
    active_layers,
    enforce_masks,
    feedback_start,
)
from evolutionary_neural_networks.brains.io import CAMERA_FILTERS, CAMERA_SECTORS, N_ACTIONS, BrainConfig


def _overlap_ok(p1_clean: dict, p2_clean: dict, overlap_min: float) -> torch.Tensor:
    """Jaccard overlap gate: True when the parents' active connections overlap enough to recombine."""
    c1 = p1_clean["conn_mask"] > 0.5
    c2 = p2_clean["conn_mask"] > 0.5
    inter = (c1 & c2).sum().float()
    union = (c1 | c2).sum().float()
    jaccard = inter / union.clamp_min(1.0)
    return jaccard >= float(overlap_min)


def _wiring_masks(key, parent, take_m, n_out):
    """Keep each memory's incoming and outgoing weights with its neuron."""
    m, n_nodes = parent["conn_mask"].shape
    if "input_w" in parent:
        sensory = randomness.bernoulli(key, 0.5, (feedback_start(parent),))
        masks = {
            "input_w": torch.cat([sensory, take_m]),
            "input_bias": randomness.bernoulli(randomness.fold_in(key, 1), 0.5, (n_nodes,)),
            "w0": take_m[:, None],
            "conn_mask": take_m[:, None],
        }
        if "camera_filters" in parent:
            # The three sectors share each detector and must inherit its outgoing weights together.
            take_filter = randomness.bernoulli(randomness.fold_in(key, 2), 0.5, (CAMERA_FILTERS,))
            columns = take_filter.repeat_interleave(4).repeat(CAMERA_SECTORS)
            masks["camera_filters"] = take_filter[:, None]
            masks["input_w"] = torch.cat([masks["input_w"], columns])
        return masks

    n_in = n_nodes - m
    take_h, take_o = take_m[:-n_out], take_m[-n_out:]
    take_io = randomness.bernoulli(key, 0.5, (n_out, n_in))
    take_ho = take_h.expand(n_out, -1)
    take_oo = take_o[:, None].expand(-1, n_out)
    take_outputs = torch.cat([take_io, take_ho, take_oo], dim=1)
    take_edge = torch.cat([take_h[:, None].expand(-1, n_nodes), take_outputs])
    return {"conn_mask": take_edge, "w0": take_edge}


def _layer_masks(key, one, two):
    """Recombine common layers independently and keep the remaining suffix with the inherited depth."""
    if "layer_gate" not in one:
        return {}
    size = one["layer_gate"].numel()
    choices = randomness.bernoulli(key, 0.5, (size + 1,))
    masks = {}
    take_layer = choices[:size]
    if "layer_count" in one:
        masks["layer_count"] = choices[-1]
        shared = active_layers(one) & active_layers(two)
        take_layer = torch.where(shared, take_layer, choices[-1])
    return {**masks, "layer_gate": take_layer, "layer_w": take_layer[:, None, None]}


def _merge_leaves(rng, p1_clean: dict, p2_clean: dict, n_out: int) -> dict:
    """Recombine the genes of two cleaned parents."""
    h_max = p1_clean["node_mask"].numel() - n_out
    k_h, k_o, k_io, k_sc, k_hrm, k_ret, k_layer = randomness.split(rng, 7)
    take_h = (
        randomness.bernoulli(k_h, 0.5, (h_max,)) if h_max > 0 else torch.empty(0, dtype=torch.bool, device=rng.device)
    )
    take_o = randomness.bernoulli(k_o, 0.5, (n_out,))
    take_m = torch.cat([take_h, take_o])  # (m,)

    masks = _wiring_masks(k_io, p1_clean, take_m, n_out)
    masks.update(_layer_masks(k_layer, p1_clean, p2_clean))
    if "td_w0" in p1_clean:
        masks["td_w0"] = randomness.bernoulli(randomness.fold_in(k_io, 3), 0.5)
    take_hrm = None
    if "hormone_logit_decay" in p1_clean:
        take_hrm = randomness.bernoulli(k_hrm, 0.5, p1_clean["hormone_logit_decay"].shape)
    take_ret = randomness.bernoulli(k_ret, 0.5)

    node_keys = ("node_mask", "retain", "oja", "stdp_f", "log_unit", "abcde", "rule_offset")
    scalar_keys = [k for k, v in p1_clean.items() if v.ndim == 0 and k not in masks]
    sc_keys = randomness.split(k_sc, max(len(scalar_keys), 1))
    child = {}
    sc_idx = 0
    # Use archive order so a round trip preserves each scalar's inheritance coin.
    for k in sorted(p1_clean):
        v1, v2 = p1_clean[k], p2_clean[k]
        if k in masks:
            child[k] = torch.where(masks[k], v2, v1)
        elif k in node_keys or k in _HORMONE_NODE_KEYS:
            child[k] = torch.where(take_m, v2, v1)
        elif k in _HORMONE_CHAN_KEYS and take_hrm is not None:
            child[k] = torch.where(take_hrm, v2, v1)
        elif k.startswith("sal_") or (k.startswith("ret_") and v1.ndim > 0):
            # Genes with one value per retina channel stay with the filter of that channel.
            child[k] = torch.where(take_ret, v2, v1)
        elif v1.ndim == 0:
            coin = randomness.bernoulli(sc_keys[sc_idx], 0.5)
            sc_idx += 1
            child[k] = torch.where(coin, v2, v1)
        else:
            raise ValueError(f"crossover has no rule for genome leaf {k!r}")
    return child


def crossover_growing(
    rng,
    p1: dict,
    p2: dict,
    *,
    overlap_min: float = 0.3,
    n_out: int = N_ACTIONS,
    n_spatial: int = 54,
) -> dict:
    """Neuron-atomic sexual crossover between two `growing` genomes.

    If the active connections have too little Jaccard overlap or the child has no links,
    return a cleaned copy of the first parent. Each memory inherits its parameters and its
    incoming weights together. Projected neurons also inherit their feedback column.
    In a direct brain, hidden-to-output columns follow their hidden neuron, output-to-output
    rows follow their output, and input-to-output edges recombine individually.

    Shared layers inherit each matrix with its gate. Extra layers follow the depth gene.
    Global plasticity and growth scalars recombine independently.
    """
    p1_clean = enforce_masks(p1, n_out=n_out, n_spatial=n_spatial)
    p1_clean = {**p1_clean, "w0": p1_clean["w0"] * p1_clean["conn_mask"]}
    p2_clean = enforce_masks(p2, n_out=n_out, n_spatial=n_spatial)
    p2_clean = {**p2_clean, "w0": p2_clean["w0"] * p2_clean["conn_mask"]}

    compat = _overlap_ok(p1_clean, p2_clean, overlap_min)
    child = _merge_leaves(rng, p1_clean, p2_clean, n_out)
    child = enforce_masks(child, n_out=n_out, n_spatial=n_spatial)
    child = {**child, "w0": child["w0"] * child["conn_mask"]}
    use_child = compat & (child["conn_mask"].sum() >= 1.0)
    return {name: torch.where(use_child, child[name], parent) for name, parent in p1_clean.items()}


def growing_crosser(config: BrainConfig, *, overlap_min: float = 0.3):
    """Returns a `(rng, p1, p2) -> child` crossover hook for matter `GrowingBrain` genomes."""
    n_out, n_spatial = config.n_outputs, config.spatial_cells

    def _cross(rng, p1, p2):
        return crossover_growing(rng, p1, p2, overlap_min=overlap_min, n_out=n_out, n_spatial=n_spatial)

    return _cross
