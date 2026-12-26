"""Neuron-atomic crossover of two `GrowingBrain` genomes, and the hook that evolution calls."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.config import _HORMONE_CHAN_KEYS, _HORMONE_NODE_KEYS, enforce_masks
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig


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
    # Use archive order so a round trip preserves each scalar's inheritance coin.
    for k in sorted(p1_clean):
        v1, v2 = p1_clean[k], p2_clean[k]
        if k in ("conn_mask", "w0"):
            child[k] = jnp.where(take_edge, v2, v1)
        elif k in ("node_mask", "retain", "oja", "stdp_f", "log_unit"):
            child[k] = jnp.where(take_m, v2, v1)
        elif k in ("abcde", "rule_offset") or k in _HORMONE_NODE_KEYS:
            child[k] = jnp.where(take_m, v2, v1)
        elif k in _HORMONE_CHAN_KEYS and take_hrm is not None:
            child[k] = jnp.where(take_hrm, v2, v1)
        elif k.startswith("sal_") or (k.startswith("ret_") and jnp.ndim(v1) > 0):
            # Genes with one value per retina channel stay with the filter of that channel.
            child[k] = jnp.where(take_ret, v2, v1)
        elif jnp.ndim(v1) == 0:
            coin = jax.random.bernoulli(sc_keys[sc_idx], 0.5)
            sc_idx += 1
            child[k] = jnp.where(coin, v2, v1)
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
    p1_clean = enforce_masks(p1, n_out=n_out, n_spatial=n_spatial)
    p1_clean = {**p1_clean, "w0": p1_clean["w0"] * p1_clean["conn_mask"]}
    p2_clean = enforce_masks(p2, n_out=n_out, n_spatial=n_spatial)
    p2_clean = {**p2_clean, "w0": p2_clean["w0"] * p2_clean["conn_mask"]}

    compat = _overlap_ok(p1_clean, p2_clean, overlap_min)
    child = _merge_leaves(rng, p1_clean, p2_clean, n_out)
    child = enforce_masks(child, n_out=n_out, n_spatial=n_spatial)
    child = {**child, "w0": child["w0"] * child["conn_mask"]}
    use_child = compat & (child["conn_mask"].sum() >= 1.0)
    return jax.tree.map(lambda c, a: jnp.where(use_child, c, a), child, p1_clean)


def growing_crosser(config: BrainConfig, *, overlap_min: float = 0.3):
    """Returns a `(rng, p1, p2) -> child` crossover hook for matter `GrowingBrain` genomes."""
    n_out, n_spatial = config.n_outputs, config.spatial_cells

    def _cross(rng, p1, p2):
        return crossover_growing(rng, p1, p2, overlap_min=overlap_min, n_out=n_out, n_spatial=n_spatial)

    return _cross
