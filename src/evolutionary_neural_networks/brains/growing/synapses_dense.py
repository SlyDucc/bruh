"""Matrix storage for synapses: one weight per node pair and an active mask, with setup, update and pruning."""

from __future__ import annotations

import torch

from evolutionary_neural_networks.brains.growing.config import (
    _input_source_mask,
    hash_uniform,
    stochastic_round,
)
from evolutionary_neural_networks.brains.plasticity import W_MAX, decay_weights


def setup_dense(brain, genome: dict, carry: dict, started: torch.Tensor, node_mask_b: torch.Tensor) -> dict:
    """Full-matrix previous weight/level/trace state for one step, gated by the valid-pair mask."""
    in_mask_b = _input_source_mask(
        brain.n_in,
        ret_mask=genome.get("ret_mask"),
        n_spatial=brain.n_spatial,
        dtype=torch.bool,
        device=node_mask_b.device,
    )
    src_mask_b = torch.cat([in_mask_b, node_mask_b])
    valid_b = node_mask_b[:, None] & src_mask_b[None, :]
    conn_mask_b = torch.where(started, carry["conn_mask"].bool(), genome["conn_mask"] > 0.5) & valid_b
    conn_mask = conn_mask_b.float()
    unit_col = None
    lvl_prev = None
    if brain.levels:
        unit_col = brain._unit(genome)[:, None]
        lvl_prev = torch.where(started, carry["level"].float(), brain.genome_levels(genome, conn_mask))
        lvl_prev = lvl_prev * conn_mask
        w_prev = lvl_prev * unit_col
    else:
        w_prev = torch.where(started, carry["w"], torch.clamp(genome["w0"], -W_MAX, W_MAX)) * conn_mask
    return {
        "src": None,
        "dst": None,
        "on_b": None,
        "on_f": None,
        "unit_all": None,
        "unit_s": None,
        "lvl_prev": lvl_prev,
        "w_prev": w_prev,
        "w_inherited": torch.clamp(genome["w0"], -W_MAX, W_MAX) * conn_mask if brain.inherit_decay else None,
        "e_prev": carry["e"] * conn_mask,
        "node_mask_b": node_mask_b,
        "lvl": lvl_prev,
        "conn_mask": conn_mask,
        "conn_mask_b": conn_mask_b,
        "unit_col": unit_col,
        "valid_b": valid_b,
        "grow_score": None,
        "sprout": None,
        "slot_idx": None,
        "cand_src": None,
        "cand_dst": None,
        "cand_score": None,
    }


def update_dense(brain, carry, started, prep: dict, rigl: dict, horm: dict, decay, jump_bits) -> dict:
    """Dense weight update: optional RigL sprouting, then the level or float Hebbian change."""
    conn_mask_b, conn_mask = prep["conn_mask_b"], prep["conn_mask"]
    w_prev, e_prev, grow_score = prep["w_prev"], prep["e_prev"], prep["grow_score"]
    sprout = torch.zeros_like(conn_mask_b)
    if brain.dense_rigl:
        # Stage 3 (Hebbian RigL): inactive valid synapses track causal running mean of pre_{t-1} * post_{t-1} * M(t).
        inactive_b = prep["valid_b"] & (~conn_mask_b)
        hebb_corr = carry["state"][:, None] * carry["last_pre"][None, :] * horm["m_col"]
        grow_score = torch.where(
            inactive_b, rigl["grow_decay"] * carry["grow_score"] + (1.0 - rigl["grow_decay"]) * hebb_corr, 0.0
        )
        sprout = inactive_b & (torch.abs(grow_score) > rigl["theta_grow"]) & (horm["eta_eff"] > 0.0) & started
        conn_mask_b = conn_mask_b | sprout
        conn_mask = conn_mask_b.float()
        w_prev = torch.where(sprout, 0.0, w_prev)
        e_prev = torch.where(sprout, 0.0, e_prev)
        grow_score = torch.where(sprout, 0.0, grow_score)
    if brain.levels:
        # Level brains: the same decay + Hebbian change, in units, rounded at random to whole levels (mean
        # exactly the float change). Seeded hash numbers keep runs reproducible.
        unit_col = prep["unit_col"]
        slot_idx = torch.arange(brain.m * brain.n_nodes, device=conn_mask.device).reshape(brain.m, brain.n_nodes)
        dlvl = (horm["eta_eff"] * horm["m_col"] * e_prev - decay * w_prev) / unit_col
        lvl = stochastic_round(dlvl, hash_uniform(jump_bits, slot_idx, 1))
        lvl = torch.clamp(prep["lvl_prev"] + lvl, -float(brain.levels), float(brain.levels)) * conn_mask
        w = lvl * unit_col
    else:
        slot_idx = None
        lvl = None
        kept = decay_weights(w_prev, decay, prep["w_inherited"])
        w = torch.clamp(kept + horm["eta_eff"] * horm["m_col"] * e_prev, -W_MAX, W_MAX) * conn_mask
    return {
        **prep,
        "conn_mask_b": conn_mask_b,
        "conn_mask": conn_mask,
        "w": w,
        "lvl": lvl,
        "e_prev": e_prev,
        "sprout": sprout,
        "grow_score": grow_score,
        "slot_idx": slot_idx,
    }


def prune_dense(carry, started, syn: dict, rigl: dict, eta_eff) -> dict:
    """Deactivate matrix entries whose weight stays under threshold for the prune-step count."""
    # The world handles metabolic/action costs and supplies the exact reward_delta next step.
    is_weak = syn["conn_mask_b"] & (torch.abs(syn["w"]) < rigl["prune_thresh"]) & (~syn["sprout"])
    prune_age_prev = carry["prune_age"]
    prune_age = torch.where(is_weak, (prune_age_prev + 1).clamp_max(32000), 0)
    do_prune = syn["conn_mask_b"] & (prune_age.float() >= rigl["prune_steps"]) & (eta_eff > 0.0) & started
    conn_mask_b = syn["conn_mask_b"] & (~do_prune)
    conn_mask = conn_mask_b.float()
    return {
        **syn,
        "conn_mask_b": conn_mask_b,
        "conn_mask": conn_mask,
        "w": syn["w"] * conn_mask,
        "e": syn["e"] * conn_mask,
        "prune_age": torch.where(conn_mask_b, prune_age, 0),
        "grow_score": torch.where(do_prune, 0.0, syn["grow_score"]),
    }
