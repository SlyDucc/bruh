"""Mutation of `GrowingBrain` genomes: Gaussian noise plus structural edits, and the hook that evolution calls.

The hook reads the output count from `BrainConfig.n_outputs`, so structural edits never delete an output neuron.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.growing.config import enforce_masks
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig
from evolutionary_neural_networks.brains.mutate.effect import effect_scale
from evolutionary_neural_networks.brains.mutate.structure import (
    add_connection,
    add_neuron,
    add_retina_channel,
    del_connection,
    del_neuron,
    del_retina_channel,
)


def _extra_connections(params, add_key, del_key, p_add, p_del, n_out, n_spatial):
    """Scale expected edits by active hidden count, with one baseline trial per 64 neurons."""
    hidden = params["node_mask"][:-n_out]
    count = (hidden > 0.5).sum()

    def extra(i, genome):
        fraction = jnp.clip((count - 64 * i) / 64.0, 0.0, 1.0)
        genome = add_connection(jax.random.fold_in(add_key, i), genome, p_add * fraction, n_spatial)
        return del_connection(jax.random.fold_in(del_key, i), genome, p_del * fraction)

    return jax.lax.fori_loop(1, (hidden.size + 63) // 64, extra, params)


def mutate_growing(
    rng,
    params: dict,
    std: float,
    *,
    scale_connections: bool = False,
    noise_scale=None,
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
    structural mutations. Works cleanly under `jax.vmap` and `jax.jit`. `noise_scale(params, noise)` can shrink the
    noise of one child (see `effect.py`). It never touches the structural edits.
    """
    k_cont, k_add_c, k_del_c, k_add_n, k_del_n, k_add_r, k_del_r = jax.random.split(rng, 7)
    mask_keys = ("conn_mask", "node_mask", "ret_mask")
    cont = {k: v for k, v in params.items() if k not in mask_keys}
    leaves, treedef = jax.tree.flatten(cont)
    keys = jax.random.split(k_cont, len(leaves))
    noise = [jax.random.normal(k, x.shape) * std for x, k in zip(leaves, keys, strict=True)]
    if noise_scale is not None:
        scale = noise_scale(params, jax.tree.unflatten(treedef, noise))
        noise = [n * scale for n in noise]
    noisy = [x + n for x, n in zip(leaves, noise, strict=True)]
    out = {**jax.tree.unflatten(treedef, noisy), **{k: params[k] for k in mask_keys if k in params}}
    out = enforce_masks(out, n_out=n_out, n_spatial=n_spatial)
    out = add_retina_channel(k_add_r, out, p_add_retina, n_spatial=n_spatial)
    out = del_retina_channel(k_del_r, out, p_del_retina, n_spatial=n_spatial)
    out = add_connection(k_add_c, out, p_add_conn, n_spatial=n_spatial)
    out = del_connection(k_del_c, out, p_del_conn)
    if scale_connections and out["node_mask"].size - n_out > 64:
        out = _extra_connections(out, k_add_c, k_del_c, p_add_conn, p_del_conn, n_out, n_spatial)
    out = add_neuron(k_add_n, out, p_add_neuron, n_out=n_out)
    out = del_neuron(k_del_n, out, p_del_neuron, n_out=n_out)
    # Keep inactive weights at 0 so newly activated connections always start fresh.
    out = {**out, "w0": out["w0"] * out["conn_mask"]}
    if jax.config.x64_enabled:
        # Keep the noise draws in full precision, then restore each field's checkpoint dtype.
        out = jax.tree.map(lambda parent, child: child.astype(parent.dtype), params, out)
    return out


def growing_mutator(config: BrainConfig, *, scale_connections: bool = False, effect: float = 0.0, probe=None):
    """Returns a `(rng, params, std) -> params` mutation hook for matter `GrowingBrain` genomes.

    A positive `effect` limits how far the noise can move the action logits on the `probe` observations.
    """
    noise_scale = effect_scale(config, probe, effect) if effect else None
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
            noise_scale=noise_scale,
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
