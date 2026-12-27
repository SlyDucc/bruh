"""List storage for synapses: one entry per active connection, with setup, growth, update and pruning."""

from __future__ import annotations

import torch

from evolutionary_neural_networks.brains.growing.config import (
    GROW_SAMPLE_FLOOR,
    _input_source_mask,
    hash_uniform,
    stochastic_round,
)
from evolutionary_neural_networks.brains.plasticity import W_MAX


def check_list_capacity(active: int, slots: int) -> None:
    """Reject a list that would discard active connections."""
    if active > slots:
        raise ValueError(f"active synapses ({active}) exceed GROW_SYNAPSE_SLOTS ({slots})")


def _list_masks(node_mask, conn_mask, h_max: int, inputs):
    """The brain always activates output nodes, even when a saved genome masks them."""
    nodes = node_mask > 0.5
    nodes[..., h_max:] = True
    sources = torch.cat([inputs, nodes], dim=-1)
    return (conn_mask > 0.5) & nodes[..., :, None] & sources[..., None, :], nodes


def list_size(node_mask, conn_mask, n_out: int):
    """Count links in integers because a float32 count can miss an extra link above 2**24.

    Quantized lists use all inputs. A floating list may need fewer slots if some retinal channels are dormant.
    """
    h_max = node_mask.shape[-1] - n_out
    n_in = conn_mask.shape[-1] - node_mask.shape[-1]
    inputs = torch.ones((*node_mask.shape[:-1], n_in), dtype=torch.bool, device=node_mask.device)
    links, nodes = _list_masks(node_mask, conn_mask, h_max, inputs)
    return links.sum(dim=(-2, -1)), nodes[..., :h_max].sum(dim=-1)


def synapse_list(brain, genome: dict) -> dict:
    """The genome's active connections as a list of `slots` entries, in slot order `dst * n_nodes + src`.

    Each entry has endpoints, an active flag and a starting weight or quantized level.
    The stage checks fixed lists and sizes floating-point lists before a batched rollout.
    See tests/python/scenarios/evolution/test_growth.py.
    """
    inputs = _input_source_mask(
        brain.n_in,
        None if brain.levels else genome.get("ret_mask"),
        brain.n_spatial,
        dtype=torch.bool,
        device=genome["node_mask"].device,
    )
    mask, _ = _list_masks(genome["node_mask"], genome["conn_mask"], brain.h_max, inputs)
    if not torch._C._functorch.is_batchedtensor(mask):
        check_list_capacity(int(mask.sum()), brain.slots)
    # Find the first position of each link count without a data-dependent output shape.
    counts = mask.flatten().cumsum(0)
    ranks = counts.new_ones((brain.slots,)).cumsum(0)
    flat = torch.searchsorted(counts, ranks)
    on = flat < mask.numel()
    flat = torch.where(on, flat, 0)
    dst, src = (flat // brain.n_nodes).int(), (flat % brain.n_nodes).int()
    w0 = genome["w0"].reshape(-1)[flat]
    if not brain.levels:
        ends = counts.reshape_as(mask)[:, -1] - 1
        return {
            "src": src,
            "dst": dst,
            "on": on,
            "w0": torch.clamp(w0, -W_MAX, W_MAX) * on,
            "ends": torch.where(mask.any(dim=1), ends, brain.slots).int(),
        }
    mag = torch.clamp(torch.round(torch.abs(w0) / brain._unit(genome)[dst]), 1.0, float(brain.levels))
    level0 = torch.sign(w0) * mag * on
    return {"src": src, "dst": dst, "on": on, "level0": level0.to(torch.int8)}


def setup_list(brain, genome: dict, carry: dict, started: torch.Tensor, node_mask_b: torch.Tensor) -> dict:
    """Synapse-list wiring and previous level/trace state for one step (genome list, or carry when growing)."""
    syn = genome["syn"] if "syn" in genome else brain.synapse_list(genome)
    src, dst, on_b = syn["src"], syn["dst"], syn["on"]
    if brain.list_rigl:
        # With lifetime growth the wiring changes, so after birth it comes from the carry.
        src = torch.where(started, carry["syn_src"], src)
        dst = torch.where(started, carry["syn_dst"], dst)
        on_b = torch.where(started, carry["syn_on"], on_b)
    on_f = on_b.float()
    if not brain.levels:
        return dict(
            src=src,
            dst=dst,
            on_f=on_f,
            ends=syn["ends"],
            conn_mask=on_f,
            lvl=None,
            w_prev=torch.where(started, carry["w"], syn["w0"]),
            w_inherited=syn["w0"] if brain.inherit_decay else None,
            e_prev=carry["syn_e"],
        )
    unit_all = brain._unit(genome)
    unit_s = unit_all[dst]
    lvl_prev = torch.where(started, carry["syn_level"], syn["level0"]).float() * on_f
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


def _list_grow(
    brain, genome, carry, started, node_mask_b, src, dst, on_b, m_node, theta_grow, grow_decay, eta_eff, bits
):
    """Lifetime growth for list brains: candidate running means of post * pre * M(t), sprouting over threshold."""
    n_nodes, c = brain.n_nodes, brain.candidates
    in_mask_b = _input_source_mask(
        brain.n_in,
        ret_mask=genome.get("ret_mask"),
        n_spatial=brain.n_spatial,
        dtype=torch.bool,
        device=node_mask_b.device,
    )
    src_ok = torch.cat([in_mask_b, node_mask_b])
    c_src, c_dst = carry["cand_src"], carry["cand_dst"]
    c_idx = c_dst * n_nodes + c_src
    taken = torch.any((c_idx[:, None] == (dst * n_nodes + src)[None, :]) & on_b[None, :], dim=1)
    k = torch.arange(c, device=src.device)
    earlier = k[None, :] < k[:, None]
    dup = torch.any((c_idx[:, None] == c_idx[None, :]) & earlier, dim=1)
    valid = node_mask_b[c_dst] & src_ok[c_src] & ~taken & ~dup & started
    corr = carry["state"][c_dst] * carry["last_pre"][c_src] * m_node[c_dst]
    score = torch.where(valid, grow_decay * carry["cand_score"] + (1.0 - grow_decay) * corr, 0.0)
    want = valid & (torch.abs(score) > theta_grow) & (eta_eff > 0.0)
    free = ~on_b
    want_rank = torch.cumsum(want, 0) - 1
    grant = want & (want_rank < free.sum())
    hit = free[:, None] & grant[None, :] & ((torch.cumsum(free, 0) - 1)[:, None] == want_rank[None, :])
    sprout = hit.any(dim=1)
    src = torch.where(sprout, torch.sum(torch.where(hit, c_src[None, :], 0), dim=1, dtype=src.dtype), src)
    dst = torch.where(sprout, torch.sum(torch.where(hit, c_dst[None, :], 0), dim=1, dtype=dst.dtype), dst)

    turn = (k == carry["grow_step"] % c) & (torch.abs(score) <= 0.5 * theta_grow)
    replace = grant | ~valid | turn

    def draw(p, u):
        cum = torch.cumsum(p, 0)
        # Count of running totals at or under the draw: a plain compare, much faster than a binary search here.
        return (cum[None, :] <= (u * cum[-1])[:, None]).sum(dim=1).clamp_max(p.shape[0] - 1).int()

    p_src = (torch.abs(carry["last_pre"]) + GROW_SAMPLE_FLOOR) * src_ok
    p_dst = (torch.abs(carry["state"]) + GROW_SAMPLE_FLOOR) * node_mask_b
    c_src = torch.where(replace, draw(p_src, hash_uniform(bits, k, 3)), c_src)
    c_dst = torch.where(replace, draw(p_dst, hash_uniform(bits, k, 4)), c_dst)
    score = torch.where(replace, 0.0, score)
    return src, dst, on_b | sprout, sprout, c_src, c_dst, score


def update_list(brain, genome, carry, started, prep: dict, rigl: dict, horm: dict, decay, jump_bits) -> dict:
    """List-brain weight update: optional lifetime growth, then the stochastic level change per synapse."""
    src, dst, on_b = prep["src"], prep["dst"], prep["on_b"]
    on_f, unit_s, lvl_prev, e_prev = prep["on_f"], prep["unit_s"], prep["lvl_prev"], prep["e_prev"]
    sprout = torch.zeros_like(on_b)
    cand_src, cand_dst, cand_score = prep["cand_src"], prep["cand_dst"], prep["cand_score"]
    m_node = horm["m_col"][:, 0] if horm["hormones"] is not None else horm["m_col"].expand(brain.m)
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
        on_f = on_b.float()
        unit_s = prep["unit_all"][dst]
        lvl_prev = torch.where(sprout, 0.0, lvl_prev)
        e_prev = torch.where(sprout, 0.0, e_prev)
    # The same slot index as the full matrix, so both forms draw the same numbers.
    slot_idx = dst.long() * brain.n_nodes + src
    m_syn = m_node[dst]
    dlvl = (horm["eta_eff"] * m_syn * e_prev - decay * (lvl_prev * unit_s)) / unit_s
    lvl = stochastic_round(dlvl, hash_uniform(jump_bits, slot_idx, 1))
    lvl = torch.clamp(lvl_prev + lvl, -float(brain.levels), float(brain.levels)) * on_f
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


def prune_list(carry, started, syn: dict, rigl: dict, eta_eff) -> dict:
    """Deactivate list entries whose weight stays under threshold for the prune-step count."""
    is_weak = syn["on_b"] & (torch.abs(syn["lvl"] * syn["unit_s"]) < rigl["prune_thresh"]) & (~syn["sprout"])
    age_prev = torch.where(started, carry["syn_age"], 0)
    syn_age = torch.where(is_weak, (age_prev + 1).clamp_max(32000), 0)
    do_prune = syn["on_b"] & (syn_age.float() >= rigl["prune_steps"]) & (eta_eff > 0.0) & started
    on_b = syn["on_b"] & (~do_prune)
    on_f = on_b.float()
    return {
        **syn,
        "on_b": on_b,
        "on_f": on_f,
        "lvl": syn["lvl"] * on_f,
        "e": syn["e"] * on_f,
        "syn_age": torch.where(on_b, syn_age, 0),
    }
