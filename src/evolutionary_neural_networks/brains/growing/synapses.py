"""Synapse setup, weight update, Oja shrinkage, and pruning stages for `GrowingBrain.apply`."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.config import (
    GROW_SAMPLE_FLOOR,
    _input_source_mask,
    hash_uniform,
    hormone_weight_count,
    stochastic_round,
)
from evolutionary_neural_networks.brains.plasticity import W_MAX


def _setup_list_state(brain, genome: dict, carry: dict, started: jnp.ndarray, node_mask_b: jnp.ndarray) -> dict:
    """Synapse-list wiring and previous level/trace state for one step (genome list, or carry when growing)."""
    syn = genome["syn"] if "syn" in genome else brain.synapse_list(genome)
    src, dst, on_b = syn["src"], syn["dst"], syn["on"]
    if brain.list_rigl:
        # With lifetime growth the wiring changes, so after birth it comes from the carry.
        src = jnp.where(started, carry["syn_src"], src)
        dst = jnp.where(started, carry["syn_dst"], dst)
        on_b = jnp.where(started, carry["syn_on"], on_b)
    on_f = on_b.astype(jnp.float32)
    if not brain.levels:
        return dict(
            src=src,
            dst=dst,
            on_f=on_f,
            ends=syn["ends"],
            conn_mask=on_f,
            lvl=None,
            w_prev=jnp.where(started, carry["w"], syn["w0"]),
            e_prev=carry["syn_e"],
        )
    unit_all = brain._unit(genome)
    unit_s = unit_all[dst]
    lvl_prev = jnp.where(started, carry["syn_level"], syn["level0"]).astype(jnp.float32) * on_f
    return {
        "src": src,
        "dst": dst,
        "on_b": on_b,
        "on_f": on_f,
        "unit_all": unit_all,
        "unit_s": unit_s,
        "lvl_prev": lvl_prev,
        "w_prev": lvl_prev * unit_s,
        "e_prev": carry["syn_e"] * on_f,
        "node_mask_b": node_mask_b,
        "lvl": None,
        "conn_mask": None,
        "conn_mask_b": None,
        "unit_col": None,
        "valid_b": None,
        "grow_score": None,
        "sprout": None,
        "slot_idx": None,
        "cand_src": None,
        "cand_dst": None,
        "cand_score": None,
    }


def _setup_dense_state(brain, genome: dict, carry: dict, started: jnp.ndarray, node_mask_b: jnp.ndarray) -> dict:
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


def _setup_synapses(brain, genome: dict, carry: dict, started: jnp.ndarray, node_mask_b: jnp.ndarray) -> dict:
    """Previous synapse state for one step, in list form for slot brains and dense form otherwise."""
    if brain.slots:
        return _setup_list_state(brain, genome, carry, started, node_mask_b)
    return _setup_dense_state(brain, genome, carry, started, node_mask_b)


def _list_grow(
    brain, genome, carry, started, node_mask_b, src, dst, on_b, m_node, theta_grow, grow_decay, eta_eff, bits
):
    """Lifetime growth for list brains: candidate running means of post * pre * M(t), sprouting over threshold."""
    n_nodes, c = brain.n_nodes, brain.candidates
    in_mask_b = _input_source_mask(
        brain.n_in, ret_mask=genome.get("ret_mask"), n_spatial=brain.n_spatial, dtype=jnp.bool_
    )
    src_ok = jnp.concatenate([in_mask_b, node_mask_b])
    c_src, c_dst = carry["cand_src"], carry["cand_dst"]
    c_idx = c_dst * n_nodes + c_src
    taken = jnp.any((c_idx[:, None] == (dst * n_nodes + src)[None, :]) & on_b[None, :], axis=1)
    earlier = jnp.arange(c)[None, :] < jnp.arange(c)[:, None]
    dup = jnp.any((c_idx[:, None] == c_idx[None, :]) & earlier, axis=1)
    valid = node_mask_b[c_dst] & src_ok[c_src] & ~taken & ~dup & started
    corr = carry["state"][c_dst] * carry["last_pre"][c_src] * m_node[c_dst]
    score = jnp.where(valid, grow_decay * carry["cand_score"] + (1.0 - grow_decay) * corr, 0.0)
    want = valid & (jnp.abs(score) > theta_grow) & (eta_eff > 0.0)
    free = ~on_b
    want_rank = jnp.cumsum(want) - 1
    grant = want & (want_rank < free.sum())
    hit = free[:, None] & grant[None, :] & ((jnp.cumsum(free) - 1)[:, None] == want_rank[None, :])
    sprout = hit.any(axis=1)
    src = jnp.where(sprout, jnp.sum(jnp.where(hit, c_src[None, :], 0), axis=1), src)
    dst = jnp.where(sprout, jnp.sum(jnp.where(hit, c_dst[None, :], 0), axis=1), dst)

    turn = (jnp.arange(c) == carry["grow_step"] % c) & (jnp.abs(score) <= 0.5 * theta_grow)
    replace = grant | ~valid | turn
    k = jnp.arange(c, dtype=jnp.uint32)

    def draw(p, u):
        cum = jnp.cumsum(p)
        # Count of running totals at or under the draw: a plain compare, much faster than a binary search here.
        return jnp.minimum((cum[None, :] <= (u * cum[-1])[:, None]).sum(axis=1), p.shape[0] - 1).astype(jnp.int32)

    p_src = (jnp.abs(carry["last_pre"]) + GROW_SAMPLE_FLOOR) * src_ok
    p_dst = (jnp.abs(carry["state"]) + GROW_SAMPLE_FLOOR) * node_mask_b
    c_src = jnp.where(replace, draw(p_src, hash_uniform(bits, k, 3)), c_src)
    c_dst = jnp.where(replace, draw(p_dst, hash_uniform(bits, k, 4)), c_dst)
    score = jnp.where(replace, 0.0, score)
    return src, dst, on_b | sprout, sprout, c_src, c_dst, score


def _update_synapses_list(brain, genome, carry, started, prep: dict, rigl: dict, horm: dict, decay, jump_bits) -> dict:
    """List-brain weight update: optional lifetime growth, then the stochastic level change per synapse."""
    src, dst, on_b = prep["src"], prep["dst"], prep["on_b"]
    on_f, unit_s, lvl_prev, e_prev = prep["on_f"], prep["unit_s"], prep["lvl_prev"], prep["e_prev"]
    sprout = jnp.zeros_like(on_b)
    cand_src, cand_dst, cand_score = prep["cand_src"], prep["cand_dst"], prep["cand_score"]
    m_node = horm["m_col"][:, 0] if horm["hormones"] is not None else jnp.full((brain.m,), horm["m_col"])
    if brain.list_rigl:
        src, dst, on_b, sprout, cand_src, cand_dst, cand_score = _list_grow(
            brain,
            genome,
            carry,
            started,
            prep["node_mask_b"],
            src,
            dst,
            on_b,
            m_node,
            rigl["theta_grow"],
            rigl["grow_decay"],
            horm["eta_eff"],
            jump_bits,
        )
        # New synapses start at level 0 with no trace, like sprouts in the full matrix.
        on_f = on_b.astype(jnp.float32)
        unit_s = prep["unit_all"][dst]
        lvl_prev = jnp.where(sprout, 0.0, lvl_prev)
        e_prev = jnp.where(sprout, 0.0, e_prev)
    # The same slot index as the full matrix, so both forms draw the same numbers.
    slot_idx = (dst * brain.n_nodes + src).astype(jnp.uint32)
    m_syn = m_node[dst]
    dlvl = (horm["eta_eff"] * m_syn * e_prev - decay * (lvl_prev * unit_s)) / unit_s
    lvl = stochastic_round(dlvl, hash_uniform(jump_bits, slot_idx, 1))
    lvl = jnp.clip(lvl_prev + lvl, -float(brain.levels), float(brain.levels)) * on_f
    return {
        **prep,
        "src": src,
        "dst": dst,
        "on_b": on_b,
        "on_f": on_f,
        "unit_s": unit_s,
        "lvl": lvl,
        "w": lvl * unit_s,
        "e_prev": e_prev,
        "sprout": sprout,
        "slot_idx": slot_idx,
        "cand_src": cand_src,
        "cand_dst": cand_dst,
        "cand_score": cand_score,
    }


def _update_synapses_dense(brain, carry, started, prep: dict, rigl: dict, horm: dict, decay, jump_bits) -> dict:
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
        w = jnp.clip((1.0 - decay) * w_prev + horm["eta_eff"] * horm["m_col"] * e_prev, -W_MAX, W_MAX) * conn_mask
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


def _update_synapses(brain, genome, carry, started, prep: dict, rigl: dict, horm: dict, decay, jump_bits) -> dict:
    """This step's synapse weights, in list form for slot brains and dense form otherwise."""
    if brain.slots and not brain.levels:
        mod = horm["m_col"]
        if brain.n_hormones:
            mod = mod[prep["dst"], 0]
        delta = horm["eta_eff"] * mod * prep["e_prev"]
        w = jnp.clip((1.0 - decay) * prep["w_prev"] + delta, -W_MAX, W_MAX)
        return {**prep, "w": w * prep["on_f"]}
    if brain.slots:
        return _update_synapses_list(brain, genome, carry, started, prep, rigl, horm, decay, jump_bits)
    return _update_synapses_dense(brain, carry, started, prep, rigl, horm, decay, jump_bits)


def _apply_oja_homeostasis(brain, genome: dict, carry, started, syn: dict, pc: dict, state, eta_eff, jump_bits) -> dict:
    """Oja shrinkage on active connections, then ADR 0004 slow homeostasis on hidden weights when PC is on."""
    w, lvl = syn["w"], syn["lvl"]
    oja_f = jnp.maximum(genome["oja"], 0.0)
    if brain.slots and not brain.levels:
        w = w * jnp.clip(1.0 - eta_eff * oja_f * state**2, 0.0, 1.0)[syn["dst"]]
    elif brain.slots:
        shrink = jnp.clip(eta_eff * oja_f * state**2, 0.0, 1.0)[syn["dst"]]
        lvl = lvl + stochastic_round(-lvl * shrink, hash_uniform(jump_bits, syn["slot_idx"], 2))
        lvl = jnp.clip(lvl, -float(brain.levels), float(brain.levels)) * syn["on_f"]
    elif brain.levels:
        shrink = jnp.clip(eta_eff * oja_f * state**2, 0.0, 1.0)[:, None]
        lvl = lvl + stochastic_round(-lvl * shrink, hash_uniform(jump_bits, syn["slot_idx"], 2))
        lvl = jnp.clip(lvl, -float(brain.levels), float(brain.levels)) * syn["conn_mask"]
        w = lvl * syn["unit_col"]
    else:
        w = w * jnp.clip(1.0 - eta_eff * oja_f * state**2, 0.0, 1.0)[:, None] * syn["conn_mask"]
    out = {**syn, "w": w, "lvl": lvl, "pc_h_act": None, "pc_x_hat": None}
    if brain.predictive:
        # ADR 0004 step 6 (Wang et al., 2026): slow homeostatic scaling on hidden weights toward target_act.
        pc_h_act = jnp.where(
            started,
            0.95 * carry["pc_h_act"] + 0.05 * (state[: brain.h_max] ** 2),
            carry["pc_h_act"],
        )
        homeo_scale = jnp.where(
            started,
            jnp.clip(1.0 + pc["eta_homeo"] * (pc["target_act"] - pc_h_act), 0.95, 1.05),
            1.0,
        )
        w_homeo = (
            w.at[: brain.h_max, :].set(jnp.clip(w[: brain.h_max, :] * homeo_scale[:, None], -W_MAX, W_MAX))
            * syn["conn_mask"]
        )
        out.update({"w": w_homeo, "pc_h_act": pc_h_act, "pc_x_hat": pc["pc_P"] @ state})
    return out


def _prune_synapses(brain, carry, started, syn: dict, rigl: dict, eta_eff) -> dict:
    """Stage 3 pruning: deactivate synapses whose weight stays under threshold for the prune-step count."""
    out = dict(syn)
    if brain.list_rigl:
        is_weak = syn["on_b"] & (jnp.abs(syn["lvl"] * syn["unit_s"]) < rigl["prune_thresh"]) & (~syn["sprout"])
        age_prev = jnp.where(started, carry["syn_age"], jnp.int16(0))
        syn_age = jnp.where(is_weak, jnp.minimum(age_prev + jnp.int16(1), jnp.int16(32000)), jnp.int16(0))
        do_prune = syn["on_b"] & (syn_age.astype(jnp.float32) >= rigl["prune_steps"]) & (eta_eff > 0.0) & started
        on_b = syn["on_b"] & (~do_prune)
        on_f = on_b.astype(jnp.float32)
        out.update(
            {
                "on_b": on_b,
                "on_f": on_f,
                "lvl": syn["lvl"] * on_f,
                "e": syn["e"] * on_f,
                "syn_age": jnp.where(on_b, syn_age, jnp.int16(0)),
            }
        )
    if brain.dense_rigl:
        # The world handles metabolic/action costs and supplies the exact reward_delta next step.
        is_weak = syn["conn_mask_b"] & (jnp.abs(syn["w"]) < rigl["prune_thresh"]) & (~syn["sprout"])
        prune_age_prev = jnp.asarray(carry["prune_age"], jnp.int16)
        prune_age = jnp.where(is_weak, jnp.minimum(prune_age_prev + jnp.int16(1), jnp.int16(32000)), jnp.int16(0))
        do_prune = (
            syn["conn_mask_b"] & (prune_age.astype(jnp.float32) >= rigl["prune_steps"]) & (eta_eff > 0.0) & started
        )
        conn_mask_b = syn["conn_mask_b"] & (~do_prune)
        conn_mask = conn_mask_b.astype(jnp.float32)
        out.update(
            {
                "conn_mask_b": conn_mask_b,
                "conn_mask": conn_mask,
                "w": syn["w"] * conn_mask,
                "e": syn["e"] * conn_mask,
                "prune_age": jnp.where(conn_mask_b, prune_age, jnp.int16(0)),
                "grow_score": jnp.where(do_prune, 0.0, syn["grow_score"]),
            }
        )
    return out


def synapse_list(brain, genome: dict) -> dict:
    """The genome's active connections as a list of `slots` entries, in slot order `dst * n_nodes + src`.

    Each entry has endpoints, an active flag and a starting weight or quantized level.
    The stage sizes traced lists before batching. See tests/python/scenarios/evolution/test_growth.py.
    """
    node_b = (genome["node_mask"] > 0.5).at[brain.h_max :].set(True)
    inputs = _input_source_mask(
        brain.n_in, None if brain.levels else genome.get("ret_mask"), brain.n_spatial, jnp.bool_
    )
    src_b = jnp.concatenate([inputs, node_b])
    mask = (genome["conn_mask"] > 0.5) & node_b[:, None] & src_b[None, :]
    active = mask.sum()
    if not isinstance(active, jax.core.Tracer) and int(active) > brain.slots:
        raise ValueError(f"active synapses ({int(active)}) exceed GROW_SYNAPSE_SLOTS ({brain.slots})")
    (flat,) = jnp.nonzero(mask.reshape(-1), size=brain.slots, fill_value=-1)
    on = flat >= 0
    flat = jnp.where(on, flat, 0)
    dst, src = flat // brain.n_nodes, flat % brain.n_nodes
    w0 = genome["w0"].reshape(-1)[flat]
    if not brain.levels:
        ends = jnp.cumsum(mask.sum(axis=1)) - 1
        return {
            "src": src,
            "dst": dst,
            "on": on,
            "w0": jnp.clip(w0, -W_MAX, W_MAX) * on,
            "ends": jnp.where(mask.any(axis=1), ends, brain.slots),
        }
    mag = jnp.clip(jnp.round(jnp.abs(w0) / brain._unit(genome)[dst]), 1.0, float(brain.levels))
    level0 = jnp.sign(w0) * mag * on
    return {"src": src.astype(jnp.int32), "dst": dst.astype(jnp.int32), "on": on, "level0": level0.astype(jnp.int8)}


def size_cost(brain, conn_mask, node_mask, genome=None, synapses=None):
    """Metabolic size cost of the active wiring (and hormone weights when priced), zero when unpriced."""
    if brain.cost_synapse == 0.0 and brain.cost_neuron == 0.0 and brain.cost_hormone == 0.0:
        return jnp.asarray(0.0, jnp.float32)
    conns = conn_mask.sum() if synapses is None else synapses
    hidden = node_mask[: brain.h_max].sum()
    cost = brain.cost_synapse * conns + brain.cost_neuron * hidden
    if brain.cost_hormone > 0.0 and brain.n_hormones > 0 and genome is not None:
        cost = cost + brain.cost_hormone * hormone_weight_count(genome, node_mask)
    return cost
