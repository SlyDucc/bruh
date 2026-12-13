"""Matter-mode `GrowingBrain` structural mutation keeps every output neuron active.

Regression test for the legacy `es.search.mutator("growing", cfg)` bug: it passed
`n_out = 4` (legacy `OUTPUT_LOGITS`) instead of `BRAIN_N_OUTPUTS` (13 or 14), so
`enforce_masks` and neuron deletion treated nine matter outputs as hidden slots.
"""

from __future__ import annotations

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain, enforce_masks, network_size
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator

SEEDS = 50


def _tiny_genome(n_out: int):
    """Inits one `GrowingBrain` genome from a tiny matter config with `n_out` outputs."""
    cfg = matter_brain_config(
        spatial_cells=4,
        spatial_channels=4,
        scalar_inputs=4,
        n_outputs=n_out,
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=4,
        GROW_MUT_DEL_NEURON=1.0,
        GROW_MUT_ADD_NEURON=0.0,
    )
    brain = GrowingBrain(cfg)
    obs = BrainObs(
        spatial=jnp.zeros((4, 4)),
        scalar=jnp.zeros((4,)),
        aim_features=jnp.zeros((4,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), jnp.bool_),
    )
    key = jax.random.PRNGKey(3)
    genome = brain.init(key, brain.initialize_carry(key, None), obs)
    params = genome["params"] if "params" in genome else genome
    return cfg, flax.core.unfreeze(params)


@pytest.mark.parametrize("n_out", [13, 14])
def test_structural_mutation_keeps_all_outputs_active(n_out: int) -> None:
    """High-delete mutation over many seeds never deactivates an output neuron."""
    cfg, genome = _tiny_genome(n_out)
    mutate = growing_mutator(cfg)
    n_nodes = genome["node_mask"].shape[0]
    h_max = n_nodes - n_out
    for seed in range(SEEDS):
        child = mutate(jax.random.PRNGKey(seed), genome, 0.01)
        np.testing.assert_array_equal(np.asarray(child["node_mask"][h_max:]), np.ones(n_out))
        enforced = enforce_masks(child, n_out=n_out)
        np.testing.assert_array_equal(np.asarray(enforced["node_mask"][h_max:]), np.ones(n_out))
        _, hidden = network_size(child, n_out=n_out)
        expected_hidden = float(np.asarray(child["node_mask"][:h_max]).sum())
        assert float(hidden) == expected_hidden


@pytest.mark.parametrize("n_out", [13, 14])
def test_network_size_counts_only_hidden_slots(n_out: int) -> None:
    """`network_size` with the matter output count reports hidden neurons only."""
    _, genome = _tiny_genome(n_out)
    enforced = enforce_masks(genome, n_out=n_out)
    n_nodes = enforced["node_mask"].shape[0]
    h_max = n_nodes - n_out
    _, hidden = network_size(enforced, n_out=n_out)
    assert float(hidden) == float(np.asarray(enforced["node_mask"][:h_max]).sum())
    assert float(hidden) <= h_max
