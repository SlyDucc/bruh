"""Structural mutation and crossover for `GrowingBrain` genomes, plus matter-mode hooks.

Replaces the legacy `es.search.mutator("growing", cfg)` factory, which read the
output count from legacy logits (4) instead of `BRAIN_N_OUTPUTS` (13 or 14),
so structural mutation could delete real matter output neurons.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.config import (
    _HORMONE_CHAN_KEYS,
    _HORMONE_NODE_KEYS,
    NEW_CONN_STD,
    UNIT_START,
    _valid_pair_mask,
    enforce_masks,
)
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig
from evolutionary_neural_networks.brains.plasticity import OJA_START, W_MAX


def _add_connection(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """With probability `p_add`, activates one random inactive valid connection with a tiny weight."""
    k_do, k_pick, k_w = jax.random.split(rng, 3)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    eligible = _valid_pair_mask(node, n_in, ret_mask=params.get("ret_mask"), n_spatial=n_spatial) & (conn < 0.5)
    flat_el = eligible.reshape(-1)
    has_any = flat_el.any()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & has_any
    logits = jnp.where(flat_el, 0.0, -1e9)
    idx = jax.random.categorical(k_pick, logits)
    dst, src = idx // n_nodes, idx % n_nodes
    new_w = NEW_CONN_STD * jax.random.normal(k_w, ())
    conn_new = conn.at[dst, src].set(jnp.where(do_it, 1.0, conn[dst, src]))
    w0_new = w0.at[dst, src].set(jnp.where(do_it, new_w, w0[dst, src]))
    return {**params, "conn_mask": conn_new, "w0": w0_new}


def _del_connection(rng, params: dict, p_del: float) -> dict:
    """With probability `p_del`, deactivates one random active connection (keeps at least 1 active)."""
    k_do, k_pick = jax.random.split(rng, 2)
    conn = params["conn_mask"]
    w0 = params["w0"]
    _, n_nodes = conn.shape
    active = conn > 0.5
    flat_act = active.reshape(-1)
    can_del = flat_act.sum() > 1
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & can_del
    logits = jnp.where(flat_act, 0.0, -1e9)
    idx = jax.random.categorical(k_pick, logits)
    dst, src = idx // n_nodes, idx % n_nodes
    conn_new = conn.at[dst, src].set(jnp.where(do_it, 0.0, conn[dst, src]))
    w0_new = w0.at[dst, src].set(jnp.where(do_it, 0.0, w0[dst, src]))
    return {**params, "conn_mask": conn_new, "w0": w0_new}


def _add_neuron(rng, params: dict, p_add: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_add`, splits a random active connection A->B into A->h_new->B (function-preserving)."""
    k_do, k_pick = jax.random.split(rng, 2)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    free = node[:h_max] < 0.5
    has_free = free.any()
    h_new = jnp.argmax(free)
    flat_act = (conn > 0.5).reshape(-1)
    has_conn = flat_act.any()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & has_free & has_conn

    idx = jax.random.categorical(k_pick, jnp.where(flat_act, 0.0, -1e9))
    dst, src = idx // n_nodes, idx % n_nodes
    w_old = w0[dst, src]
    # Small linear-regime gain alpha >= 0.25 so tanh(alpha * u) * (w_old / alpha) approximates w_old * u.
    alpha = jnp.maximum(0.25, jnp.abs(w_old) / W_MAX)
    w_in = alpha
    w_out = jnp.clip(w_old / alpha, -W_MAX, W_MAX)

    node_new = node.at[h_new].set(jnp.where(do_it, 1.0, node[h_new]))
    conn_split = conn.at[dst, src].set(0.0).at[h_new, src].set(1.0).at[dst, n_in + h_new].set(1.0)
    w0_split = w0.at[dst, src].set(0.0).at[h_new, src].set(w_in).at[dst, n_in + h_new].set(w_out)
    retain_split = params["retain"].at[h_new].set(0.0)
    abcde_split = params["abcde"].at[:, h_new].set(0.0)
    oja_split = params["oja"].at[h_new].set(OJA_START)
    out = {
        **params,
        "node_mask": node_new,
        "conn_mask": jnp.where(do_it, conn_split, conn),
        "w0": jnp.where(do_it, w0_split, w0),
        "retain": jnp.where(do_it, retain_split, params["retain"]),
        "abcde": jnp.where(do_it, abcde_split, params["abcde"]),
        "oja": jnp.where(do_it, oja_split, params["oja"]),
    }
    for hk in _HORMONE_NODE_KEYS:
        if hk in out:
            out[hk] = jnp.where(do_it, out[hk].at[:, h_new].set(0.0), out[hk])
    if "stdp_f" in out:
        out["stdp_f"] = jnp.where(do_it, out["stdp_f"].at[h_new].set(0.0), out["stdp_f"])
    if "log_unit" in out:
        # A free slot's unit drifts under mutation while unused; a new neuron starts from the fresh unit.
        fresh = out["log_unit"].at[h_new].set(jnp.log(UNIT_START))
        out["log_unit"] = jnp.where(do_it, fresh, out["log_unit"])
    return out


def _del_neuron(rng, params: dict, p_del: float, n_out: int = N_ACTIONS) -> dict:
    """With probability `p_del`, removes a random active hidden neuron and its incident connections."""
    k_do, k_pick = jax.random.split(rng, 2)
    node = params["node_mask"]
    conn = params["conn_mask"]
    w0 = params["w0"]
    m, n_nodes = conn.shape
    n_in = n_nodes - m
    h_max = m - n_out
    if h_max <= 0:
        return params
    act_h = node[:h_max] > 0.5
    has_h = act_h.any()
    h_del = jax.random.categorical(k_pick, jnp.where(act_h, 0.0, -1e9))
    # Only delete if at least one active connection remains outside the deleted neuron's row/column.
    row_mask = jnp.arange(m)[:, None] != h_del
    col_mask = jnp.arange(n_nodes)[None, :] != (n_in + h_del)
    keep_conn = row_mask & col_mask
    remaining = (conn * keep_conn).sum()
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & has_h & (remaining >= 1.0)
    node_new = node.at[h_del].set(jnp.where(do_it, 0.0, node[h_del]))
    conn_new = jnp.where(do_it, conn * keep_conn, conn)
    w0_new = jnp.where(do_it, w0 * keep_conn, w0)
    out = {**params, "node_mask": node_new, "conn_mask": conn_new, "w0": w0_new}
    for hk in _HORMONE_NODE_KEYS:
        if hk in out:
            out[hk] = jnp.where(do_it, out[hk].at[:, h_del].set(0.0), out[hk])
    if "stdp_f" in out:
        out["stdp_f"] = jnp.where(do_it, out["stdp_f"].at[h_del].set(0.0), out["stdp_f"])
    return out


def _add_retina_channel(rng, params: dict, p_add: float, n_spatial: int = 54) -> dict:
    """With probability `p_add`, activates one inactive retinal channel and wires one initial synapse from it."""
    if "ret_mask" not in params:
        return params
    k_do, k_w, k_a, k_b, k_sp, k_dst, k_cw = jax.random.split(rng, 7)
    rmask = params["ret_mask"]
    c_ret = int(rmask.shape[0])
    free = rmask < 0.5
    c_new = jnp.argmax(free)
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_add, 0.0, 1.0)) & free.any()
    c_cell = params["ret_w0"].shape[0]
    new_col = 0.3 * jax.random.normal(k_w, (c_cell,), jnp.float32)
    sp_idx = jax.random.randint(k_sp, (), 0, n_spatial)
    src = sp_idx * c_ret + c_new
    dst = jax.random.categorical(k_dst, jnp.where(params["node_mask"] > 0.5, 0.0, -1e9))
    new_conn_w = NEW_CONN_STD * jax.random.normal(k_cw, ())
    conn = params["conn_mask"]
    w0 = params["w0"]
    return {
        **params,
        "ret_mask": rmask.at[c_new].set(jnp.where(do_it, 1.0, rmask[c_new])),
        "ret_w0": jnp.where(do_it, params["ret_w0"].at[:, c_new].set(new_col), params["ret_w0"]),
        "ret_a": params["ret_a"]
        .at[c_new]
        .set(jnp.where(do_it, 0.3 * jax.random.normal(k_a, ()), params["ret_a"][c_new])),
        "ret_b": params["ret_b"]
        .at[c_new]
        .set(jnp.where(do_it, 0.3 * jax.random.normal(k_b, ()), params["ret_b"][c_new])),
        "ret_log_eta": params["ret_log_eta"]
        .at[c_new]
        .set(jnp.where(do_it, jnp.log(0.2), params["ret_log_eta"][c_new])),
        "ret_logit_trace": params["ret_logit_trace"]
        .at[c_new]
        .set(jnp.where(do_it, -2.0, params["ret_logit_trace"][c_new])),
        "ret_log_decay": params["ret_log_decay"]
        .at[c_new]
        .set(jnp.where(do_it, jnp.log(0.005), params["ret_log_decay"][c_new])),
        "conn_mask": conn.at[dst, src].set(jnp.where(do_it, 1.0, conn[dst, src])),
        "w0": w0.at[dst, src].set(jnp.where(do_it, new_conn_w, w0[dst, src])),
    }


def _del_retina_channel(rng, params: dict, p_del: float, n_spatial: int = 54) -> dict:
    """With probability `p_del`, deactivates one unused active retinal channel (keeps at least 1 active)."""
    if "ret_mask" not in params:
        return params
    k_do, k_pick = jax.random.split(rng, 2)
    rmask = params["ret_mask"]
    act = rmask > 0.5
    c_ret = int(rmask.shape[0])
    n_sp_in = n_spatial * c_ret
    m, _n_nodes = params["conn_mask"].shape
    ch_syn = (params["conn_mask"][:, :n_sp_in].reshape(m, n_spatial, c_ret) > 0.5).sum(axis=(0, 1))
    unused = act & (ch_syn == 0)
    c_del = jax.random.categorical(k_pick, jnp.where(unused, 0.0, -1e9))
    do_it = jax.random.bernoulli(k_do, jnp.clip(p_del, 0.0, 1.0)) & (act.sum() > 1) & unused.any()
    return {
        **params,
        "ret_mask": rmask.at[c_del].set(jnp.where(do_it, 0.0, rmask[c_del])),
    }


def _extra_connections(params, add_key, del_key, p_add, p_del, n_out, n_spatial):
    """Scale expected edits by active hidden count, with one baseline trial per 64 neurons."""
    hidden = params["node_mask"][:-n_out]
    count = (hidden > 0.5).sum()

    def extra(i, genome):
        fraction = jnp.clip((count - 64 * i) / 64.0, 0.0, 1.0)
        genome = _add_connection(jax.random.fold_in(add_key, i), genome, p_add * fraction, n_spatial)
        return _del_connection(jax.random.fold_in(del_key, i), genome, p_del * fraction)

    return jax.lax.fori_loop(1, (hidden.size + 63) // 64, extra, params)


def mutate_growing(
    rng,
    params: dict,
    std: float,
    *,
    scale_connections: bool = False,
    p_add_conn: float = 0.25,
    p_del_conn: float = 0.15,
    p_add_neuron: float = 0.08,
    p_del_neuron: float = 0.04,
    p_add_retina: float = 0.04,
    p_del_retina: float = 0.04,
    n_out: int = N_ACTIONS,
    n_spatial: int = 54,
) -> dict:
    """Mutates a single `growing` genome: continuous Gaussian noise plus structural connection/neuron mutations.

    Binary masks (`conn_mask`, `node_mask`, `ret_mask`) are never given Gaussian noise; they change only through
    structural mutations. Works cleanly under `jax.vmap` and `jax.jit`.
    """
    k_cont, k_add_c, k_del_c, k_add_n, k_del_n, k_add_r, k_del_r = jax.random.split(rng, 7)
    mask_keys = ("conn_mask", "node_mask", "ret_mask")
    cont = {k: v for k, v in params.items() if k not in mask_keys}
    leaves, treedef = jax.tree.flatten(cont)
    keys = jax.random.split(k_cont, len(leaves))
    noisy = [x + jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    out = {**jax.tree.unflatten(treedef, noisy), **{k: params[k] for k in mask_keys if k in params}}
    out = enforce_masks(out, n_out=n_out, n_spatial=n_spatial)
    out = _add_retina_channel(k_add_r, out, p_add_retina, n_spatial=n_spatial)
    out = _del_retina_channel(k_del_r, out, p_del_retina, n_spatial=n_spatial)
    out = _add_connection(k_add_c, out, p_add_conn, n_spatial=n_spatial)
    out = _del_connection(k_del_c, out, p_del_conn)
    if scale_connections and out["node_mask"].size - n_out > 64:
        out = _extra_connections(out, k_add_c, k_del_c, p_add_conn, p_del_conn, n_out, n_spatial)
    out = _add_neuron(k_add_n, out, p_add_neuron, n_out=n_out)
    out = _del_neuron(k_del_n, out, p_del_neuron, n_out=n_out)
    # Keep inactive weights at 0 so newly activated connections always start fresh.
    out = {**out, "w0": out["w0"] * out["conn_mask"]}
    return out


def _overlap_ok(p1_clean: dict, p2_clean: dict, overlap_min: float) -> jnp.ndarray:
    """Jaccard overlap gate: True when the parents' active connections overlap enough to recombine."""
    c1 = p1_clean["conn_mask"] > 0.5
    c2 = p2_clean["conn_mask"] > 0.5
    inter = (c1 & c2).sum().astype(jnp.float32)
    union = (c1 | c2).sum().astype(jnp.float32)
    jaccard = inter / jnp.maximum(union, 1.0)
    return jaccard >= float(overlap_min)


def _merge_leaves(rng, p1_clean: dict, p2_clean: dict, n_out: int) -> dict:
    """Neuron-atomic merge of two cleaned parents: per-neuron coins, uniform input-to-output edges."""
    m, n_nodes = p1_clean["conn_mask"].shape
    n_in = n_nodes - m
    h_max = m - n_out

    k_h, k_o, k_io, k_sc, k_hrm, k_ret = jax.random.split(rng, 6)
    take_h = jax.random.bernoulli(k_h, 0.5, (h_max,)) if h_max > 0 else jnp.zeros((0,), jnp.bool_)
    take_o = jax.random.bernoulli(k_o, 0.5, (n_out,))
    take_m = jnp.concatenate([take_h, take_o])  # (m,)

    # Build edge selection mask (m, n_nodes):
    # - Hidden rows [0:h_max, :] follow take_h[h]
    # - Output rows [h_max:m, :n_in] follow uniform per-edge coin
    # - Output rows [h_max:m, n_in:n_in+h_max] follow take_h[h] (atomic outgoing column of hidden neuron h)
    # - Output rows [h_max:m, n_in+h_max:] follow take_o[o]
    take_io = jax.random.bernoulli(k_io, 0.5, (n_out, n_in))
    take_ho = jnp.broadcast_to(take_h[None, :], (n_out, h_max))
    take_oo = jnp.broadcast_to(take_o[:, None], (n_out, n_out))
    take_out_rows = jnp.concatenate([take_io, take_ho, take_oo], axis=1)  # (n_out, n_nodes)
    take_hid_rows = jnp.broadcast_to(take_h[:, None], (h_max, n_nodes))  # (h_max, n_nodes)
    take_edge = jnp.concatenate([take_hid_rows, take_out_rows], axis=0)  # (m, n_nodes)

    take_hrm = None
    if "hormone_logit_decay" in p1_clean:
        take_hrm = jax.random.bernoulli(k_hrm, 0.5, p1_clean["hormone_logit_decay"].shape)
    take_ret = jax.random.bernoulli(k_ret, 0.5)

    scalar_keys = [k for k, v in p1_clean.items() if jnp.ndim(v) == 0]
    sc_keys = jax.random.split(k_sc, max(len(scalar_keys), 1))
    child = {}
    sc_idx = 0
    for k in p1_clean:
        v1, v2 = p1_clean[k], p2_clean[k]
        if k in ("conn_mask", "w0"):
            child[k] = jnp.where(take_edge, v2, v1)
        elif k in ("node_mask", "retain", "oja", "stdp_f", "log_unit"):
            child[k] = jnp.where(take_m, v2, v1)
        elif k == "abcde" or k in _HORMONE_NODE_KEYS:
            child[k] = jnp.where(take_m[None, :], v2, v1)
        elif k in _HORMONE_CHAN_KEYS and take_hrm is not None:
            child[k] = jnp.where(take_hrm, v2, v1)
        elif k in ("ret_w0", "ret_mask") or k.startswith("sal_"):
            child[k] = jnp.where(take_ret, v2, v1)
        elif jnp.ndim(v1) == 0:
            coin = jax.random.bernoulli(sc_keys[sc_idx], 0.5)
            sc_idx += 1
            child[k] = jnp.where(coin, v2, v1)
        else:
            child[k] = v1
    return child


def crossover_growing(
    rng,
    p1: dict,
    p2: dict,
    *,
    overlap_min: float = 0.3,
    n_out: int = N_ACTIONS,
) -> dict:
    """Neuron-atomic sexual crossover between two `growing` genomes (compatible with `jax.vmap` / `jax.jit`).

    - Structural compatibility gate: computes Jaccard overlap of active `conn_mask` entries; if below
      `overlap_min`, falls back to an asexual copy of `p1` so incompatible topologies do not scramble.
    - Global plasticity/growth scalars: independent uniform 50/50 choice per scalar key.
    - Hidden neurons (`0..H_max-1`): swapped atomically per slot `h` — `node_mask[h]`, `abcde[:, h]`,
      `retain[h]`, `oja[h]`, the entire incoming row `[h, :]`, and the outgoing motor column `[H_max:, n_in + h]`
      all come from the same parent.
    - Direct `input -> output` edges recombine uniformly per edge; output node parameters and `out -> out`
      edges follow a per-output coin. Masks are enforced and inactive `w0` zeroed.
    """
    p1_clean = enforce_masks(p1, n_out=n_out)
    p1_clean = {**p1_clean, "w0": p1_clean["w0"] * p1_clean["conn_mask"]}
    p2_clean = enforce_masks(p2, n_out=n_out)
    p2_clean = {**p2_clean, "w0": p2_clean["w0"] * p2_clean["conn_mask"]}

    compat = _overlap_ok(p1_clean, p2_clean, overlap_min)
    child = _merge_leaves(rng, p1_clean, p2_clean, n_out)
    child = enforce_masks(child, n_out=n_out)
    child = {**child, "w0": child["w0"] * child["conn_mask"]}
    use_child = compat & (child["conn_mask"].sum() >= 1.0)
    return jax.tree.map(lambda c, a: jnp.where(use_child, c, a), child, p1_clean)


def growing_mutator(config: BrainConfig, *, scale_connections: bool = False):
    """Returns a `(rng, params, std) -> params` mutation hook for matter `GrowingBrain` genomes."""
    p_add_c = config.mut_add_conn
    p_del_c = config.mut_del_conn
    p_add_n = config.mut_add_neuron
    p_del_n = config.mut_del_neuron
    p_add_r = config.mut_add_retina
    p_del_r = config.mut_del_retina
    n_out = config.n_outputs
    n_spatial = config.spatial_cells

    def _mut(rng, params, std: float):
        return mutate_growing(
            rng,
            params,
            std,
            scale_connections=scale_connections,
            p_add_conn=p_add_c,
            p_del_conn=p_del_c,
            p_add_neuron=p_add_n,
            p_del_neuron=p_del_n,
            p_add_retina=p_add_r,
            p_del_retina=p_del_r,
            n_out=n_out,
            n_spatial=n_spatial,
        )

    return _mut


def growing_crosser(config: BrainConfig, *, overlap_min: float = 0.3):
    """Returns a `(rng, p1, p2) -> child` crossover hook for matter `GrowingBrain` genomes."""
    n_out = config.n_outputs

    def _cross(rng, p1, p2):
        return crossover_growing(rng, p1, p2, overlap_min=overlap_min, n_out=n_out)

    return _cross
