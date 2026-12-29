"""Mutation of `GrowingBrain` genomes: Gaussian noise plus structural edits, and the hook that evolution calls.

The hook reads the output count from `BrainConfig.n_outputs`, so structural edits never delete an output neuron.
"""

from __future__ import annotations

import math

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing.config import active_layers, enforce_masks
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


def _disabled(rate):
    """Skip fixed zero-rate operations without inspecting per-child rates inside vmap."""
    return isinstance(rate, (int, float)) and rate == 0


def _extra_connections(params, add_key, del_key, p_add, p_del, n_out, n_spatial):
    """Scale expected edits by active hidden count, with one baseline trial per 64 neurons."""
    hidden = params["node_mask"][:-n_out]
    count = (hidden > 0.5).sum()

    for i in range(1, (hidden.numel() + 63) // 64):
        fraction = ((count - 64 * i) / 64.0).clamp(0.0, 1.0)
        if not _disabled(p_add):
            params = add_connection(randomness.fold_in(add_key, i), params, p_add * fraction, n_spatial)
        if not _disabled(p_del):
            params = del_connection(randomness.fold_in(del_key, i), params, p_del * fraction)
    return params


def _scale_matrices(noise, scale_dense):
    """Match the initial 1/sqrt(fan-in) scale before limiting changes to action logits."""
    if scale_dense:
        for name in ("input_w", "layer_w", "w0"):
            noise[name] = noise[name] / math.sqrt(noise[name].shape[-1])
    if "td_w0" in noise:
        noise["td_w0"] = noise["td_w0"] / math.sqrt(noise["td_w0"].shape[-1])


def perturb(key, genome: dict, std: float, frozen: tuple[str, ...], limit, *, scale_dense=False) -> dict:
    """Draw noise in archive order, with new genes last to preserve the original genes' random streams."""
    if _disabled(std):
        return genome
    order = {
        "layer_gate": 1,
        "layer_w": 2,
        "input_w": 3,
        "input_bias": 4,
        "camera_filters": 5,
        "td_w0": 6,
        "td_log_eta": 7,
    }
    names = sorted(genome.keys() - frozen - {"layer_count"}, key=lambda name: (order.get(name, 0), name))
    keys = randomness.split(key, len(names))
    noise = {name: std * randomness.normal(k, genome[name].shape) for name, k in zip(names, keys, strict=True)}
    _scale_matrices(noise, scale_dense)
    if "layer_count" in genome and "layer_gate" in genome:
        active = active_layers(genome)
        if "layer_gate" in noise:
            noise["layer_gate"] = noise["layer_gate"] * active
        if "layer_w" in noise:
            noise["layer_w"] = noise["layer_w"] * active[..., None, None]
    scale = 1.0 if limit is None else limit(genome, noise)
    updated = {name: (genome[name] + scale * noise[name]).to(genome[name].dtype) for name in names}
    return {**genome, **updated}


def mutate_growing(
    rng,
    params: dict,
    std: float,
    *,
    scale_connections: bool = False,
    noise_scale=None,
    scale_dense=False,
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

    Only structural edits change binary masks (`conn_mask`, `node_mask`, `ret_mask`).
    The optional `noise_scale(params, noise)` shrinks one child's noise independently of structural edits.
    """
    k_cont, k_add_c, k_del_c, k_add_n, k_del_n, k_add_r, k_del_r = randomness.split(rng, 7)
    mask_keys = ("conn_mask", "node_mask", "ret_mask")
    out = perturb(k_cont, params, std, mask_keys, noise_scale, scale_dense=scale_dense)
    out = enforce_masks(out, n_out=n_out, n_spatial=n_spatial)
    if not _disabled(p_add_retina):
        out = add_retina_channel(k_add_r, out, p_add_retina, n_spatial=n_spatial)
    if not _disabled(p_del_retina):
        out = del_retina_channel(k_del_r, out, p_del_retina, n_spatial=n_spatial)
    if not _disabled(p_add_conn):
        out = add_connection(k_add_c, out, p_add_conn, n_spatial=n_spatial)
    if not _disabled(p_del_conn):
        out = del_connection(k_del_c, out, p_del_conn)
    if scale_connections and out["node_mask"].numel() - n_out > 64:
        out = _extra_connections(out, k_add_c, k_del_c, p_add_conn, p_del_conn, n_out, n_spatial)
    if not _disabled(p_add_neuron):
        out = add_neuron(k_add_n, out, p_add_neuron, n_out=n_out)
    if not _disabled(p_del_neuron):
        out = del_neuron(k_del_n, out, p_del_neuron, n_out=n_out)
    # Keep inactive weights at 0 so newly activated connections always start fresh.
    return {**out, "w0": out["w0"] * out["conn_mask"]}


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
            scale_dense=config.plastic_layers,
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
