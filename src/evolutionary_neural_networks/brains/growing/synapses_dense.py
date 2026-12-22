"""Matrix storage for synapses: one weight per node pair and an active mask, with setup, update and pruning."""

from __future__ import annotations

import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.config import (
    _input_source_mask,
    hash_uniform,
    stochastic_round,
)
from evolutionary_neural_networks.brains.plasticity import W_MAX


def setup_dense(brain, genome: dict, carry: dict, started: jnp.ndarray, node_mask_b: jnp.ndarray) -> dict:
    """Full-matrix previous weight/level/trace state for one step, gated by the valid-pair mask."""
    in_mask_b = _input_source_mask(
        brain.n_in, ret_mask=genome.get("ret_mask"), n_spatial=brain.n_spatial, dtype=jnp.bool_
    )
    src_mask_b = jnp.concatenate([in_mask_b, node_mask_b])
    valid_b = node_mask_b[:, None] & src_mask_b[None, :]
    conn_mask_b = jnp.where(started, jnp.asarray(carry["conn_mask"], jnp.bool_), genome["conn_mask"] > 0.5) & valid_b
    conn_mask = conn_mask_b.astype(jnp.float32)
    unit_col = None
    lvl_prev = None
    if brain.levels:
        unit_col = brain._unit(genome)[:, None]
        lvl_prev = jnp.where(started, carry["level"].astype(jnp.float32), brain.genome_levels(genome, conn_mask))
        lvl_prev = lvl_prev * conn_mask
        w_prev = lvl_prev * unit_col
    else:
        w_prev = jnp.where(started, carry["w"], jnp.clip(genome["w0"], -W_MAX, W_MAX)) * conn_mask
    return {
        "src": None,
        "dst": None,
        "on_b": None,
        "on_f": None,
        "unit_all": None,
        "unit_s": None,
        "lvl_prev": lvl_prev,
        "w_prev": w_prev,
        "w_born": jnp.clip(genome["w0"], -W_MAX, W_MAX) * conn_mask if brain.config.inherit_decay else None,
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
    sprout = jnp.zeros_like(conn_mask_b)
    if brain.dense_rigl:
        # Stage 3 (Hebbian RigL): inactive valid synapses track causal running mean of pre_{t-1} * post_{t-1} * M(t).
        inactive_b = prep["valid_b"] & (~conn_mask_b)
        hebb_corr = carry["state"][:, None] * carry["last_pre"][None, :] * horm["m_col"]
        grow_score = jnp.where(
            inactive_b, rigl["grow_decay"] * carry["grow_score"] + (1.0 - rigl["grow_decay"]) * hebb_corr, 0.0
        )
        sprout = inactive_b & (jnp.abs(grow_score) > rigl["theta_grow"]) & (horm["eta_eff"] > 0.0) & started
        conn_mask_b = conn_mask_b | sprout
        conn_mask = conn_mask_b.astype(jnp.float32)
        w_prev = jnp.where(sprout, 0.0, w_prev)
        e_prev = jnp.where(sprout, 0.0, e_prev)
        grow_score = jnp.where(sprout, 0.0, grow_score)
    if brain.levels:
        # Level brains: the same decay + Hebbian change, in units, rounded at random to whole levels (mean
        # exactly the float change). Seeded hash numbers keep runs reproducible.
        unit_col = prep["unit_col"]
        slot_idx = jnp.arange(brain.m * brain.n_nodes, dtype=jnp.uint32).reshape(brain.m, brain.n_nodes)
        dlvl = (horm["eta_eff"] * horm["m_col"] * e_prev - decay * w_prev) / unit_col
        lvl = stochastic_round(dlvl, hash_uniform(jump_bits, slot_idx, 1))
        lvl = jnp.clip(prep["lvl_prev"] + lvl, -float(brain.levels), float(brain.levels)) * conn_mask
        w = lvl * unit_col
    else:
        slot_idx = None
        lvl = None
        kept = (1.0 - decay) * w_prev
        if brain.config.inherit_decay:
            kept = kept + decay * prep["w_born"]
        w = jnp.clip(kept + horm["eta_eff"] * horm["m_col"] * e_prev, -W_MAX, W_MAX) * conn_mask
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
    is_weak = syn["conn_mask_b"] & (jnp.abs(syn["w"]) < rigl["prune_thresh"]) & (~syn["sprout"])
    prune_age_prev = jnp.asarray(carry["prune_age"], jnp.int16)
    prune_age = jnp.where(is_weak, jnp.minimum(prune_age_prev + jnp.int16(1), jnp.int16(32000)), jnp.int16(0))
    do_prune = syn["conn_mask_b"] & (prune_age.astype(jnp.float32) >= rigl["prune_steps"]) & (eta_eff > 0.0) & started
    conn_mask_b = syn["conn_mask_b"] & (~do_prune)
    conn_mask = conn_mask_b.astype(jnp.float32)
    return {
        **syn,
        "conn_mask_b": conn_mask_b,
        "conn_mask": conn_mask,
        "w": syn["w"] * conn_mask,
        "e": syn["e"] * conn_mask,
        "prune_age": jnp.where(conn_mask_b, prune_age, jnp.int16(0)),
        "grow_score": jnp.where(do_prune, 0.0, syn["grow_score"]),
    }
