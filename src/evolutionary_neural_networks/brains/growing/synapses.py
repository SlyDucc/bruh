"""Synapse stages for `GrowingBrain.apply`: setup, weight update, Oja shrinkage and pruning.

Slot brains keep synapses in a list (`synapses_list.py`). Other brains use a full matrix (`synapses_dense.py`).
"""

from __future__ import annotations

import torch

from evolutionary_neural_networks.brains.growing.config import (
    hash_uniform,
    stochastic_round,
)
from evolutionary_neural_networks.brains.growing.synapses_dense import prune_dense, setup_dense, update_dense
from evolutionary_neural_networks.brains.growing.synapses_list import prune_list, setup_list, update_list
from evolutionary_neural_networks.brains.plasticity import W_MAX, decay_weights


def _setup_synapses(brain, genome: dict, carry: dict, started: torch.Tensor, node_mask_b: torch.Tensor) -> dict:
    """Previous synapse state for one step, in list form for slot brains and dense form otherwise."""
    if brain.slots:
        return setup_list(brain, genome, carry, started, node_mask_b)
    return setup_dense(brain, genome, carry, started, node_mask_b)


def _update_synapses(brain, genome, carry, started, prep: dict, rigl: dict, horm: dict, decay, jump_bits) -> dict:
    """This step's synapse weights, in list form for slot brains and dense form otherwise."""
    if brain.slots and not brain.levels:
        mod = horm["m_col"]
        if brain.n_hormones:
            mod = mod[prep["dst"], 0]
        delta = horm["eta_eff"] * mod * prep["e_prev"]
        kept = decay_weights(prep["w_prev"], decay, prep["w_inherited"])
        w = torch.clamp(kept + delta, -W_MAX, W_MAX)
        return {**prep, "w": w * prep["on_f"]}
    if brain.slots:
        return update_list(brain, genome, carry, started, prep, rigl, horm, decay, jump_bits)
    return update_dense(brain, carry, started, prep, rigl, horm, decay, jump_bits)


def _apply_oja_homeostasis(brain, genome: dict, carry, started, syn: dict, pc: dict, state, eta_eff, jump_bits) -> dict:
    """Oja shrinkage on active connections, then ADR 0004 slow homeostasis on hidden weights when PC is on."""
    w, lvl = syn["w"], syn["lvl"]
    oja_f = genome["oja"].clamp_min(0.0)
    if brain.slots and not brain.levels:
        w = w * torch.clamp(1.0 - eta_eff * oja_f * state**2, 0.0, 1.0)[syn["dst"]]
    elif brain.slots:
        shrink = torch.clamp(eta_eff * oja_f * state**2, 0.0, 1.0)[syn["dst"]]
        lvl = lvl + stochastic_round(-lvl * shrink, hash_uniform(jump_bits, syn["slot_idx"], 2))
        lvl = torch.clamp(lvl, -float(brain.levels), float(brain.levels)) * syn["on_f"]
    elif brain.levels:
        shrink = torch.clamp(eta_eff * oja_f * state**2, 0.0, 1.0)[:, None]
        lvl = lvl + stochastic_round(-lvl * shrink, hash_uniform(jump_bits, syn["slot_idx"], 2))
        lvl = torch.clamp(lvl, -float(brain.levels), float(brain.levels)) * syn["conn_mask"]
        w = lvl * syn["unit_col"]
    else:
        w = w * torch.clamp(1.0 - eta_eff * oja_f * state**2, 0.0, 1.0)[:, None] * syn["conn_mask"]
    out = {**syn, "w": w, "lvl": lvl, "pc_h_act": None, "pc_x_hat": None}
    if brain.predictive:
        # ADR 0004 step 6 (Wang et al., 2026): slow homeostatic scaling on hidden weights toward target_act.
        pc_h_act = torch.where(
            started,
            0.95 * carry["pc_h_act"] + 0.05 * (state[: brain.h_max] ** 2),
            carry["pc_h_act"],
        )
        homeo_scale = torch.where(
            started,
            torch.clamp(1.0 + pc["eta_homeo"] * (pc["target_act"] - pc_h_act), 0.95, 1.05),
            1.0,
        )
        hidden = torch.clamp(w[: brain.h_max] * homeo_scale[:, None], -W_MAX, W_MAX)
        w_homeo = torch.cat((hidden, w[brain.h_max :])) * syn["conn_mask"]
        out.update({"w": w_homeo, "pc_h_act": pc_h_act, "pc_x_hat": pc["pc_P"] @ state})
    return out


def _prune_synapses(brain, carry, started, syn: dict, rigl: dict, eta_eff) -> dict:
    """Stage 3 pruning for the storage form in use. Brains without lifetime growth keep their synapses."""
    if brain.list_rigl:
        return prune_list(carry, started, syn, rigl, eta_eff)
    if brain.dense_rigl:
        return prune_dense(carry, started, syn, rigl, eta_eff)
    return dict(syn)
