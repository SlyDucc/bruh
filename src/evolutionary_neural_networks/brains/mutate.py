"""Matter-mode mutation and crossover hooks for `GrowingBrain` genomes.

Replaces the legacy `es.search.mutator("growing", cfg)` factory, which read the
output count from legacy logits (4) instead of `BRAIN_N_OUTPUTS` (13 or 14),
so structural mutation could delete real matter output neurons.
"""

from __future__ import annotations

from evolutionary_neural_networks.brains.growing import crossover_growing, mutate_growing


def growing_mutator(config: dict):
    """Returns a `(rng, params, std) -> params` mutation hook for matter `GrowingBrain` genomes."""
    p_add_c = float(config.get("GROW_MUT_ADD_CONN", 0.25))
    p_del_c = float(config.get("GROW_MUT_DEL_CONN", 0.15))
    p_add_n = float(config.get("GROW_MUT_ADD_NEURON", 0.08))
    p_del_n = float(config.get("GROW_MUT_DEL_NEURON", 0.04))
    n_out = int(config["BRAIN_N_OUTPUTS"])

    def _mut(rng, params, std: float):
        return mutate_growing(
            rng,
            params,
            std,
            p_add_conn=p_add_c,
            p_del_conn=p_del_c,
            p_add_neuron=p_add_n,
            p_del_neuron=p_del_n,
            n_out=n_out,
        )

    return _mut


def growing_crosser(config: dict, *, overlap_min: float = 0.3):
    """Returns a `(rng, p1, p2) -> child` crossover hook for matter `GrowingBrain` genomes."""
    n_out = int(config["BRAIN_N_OUTPUTS"])

    def _cross(rng, p1, p2):
        return crossover_growing(rng, p1, p2, overlap_min=overlap_min, n_out=n_out)

    return _cross
