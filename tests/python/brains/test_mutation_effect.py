"""Check that the mutation effect limit shrinks noise only, by the largest scale that fits."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _brains_io_helpers import _live

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import _dummy_obs, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.brains.mutate.effect import HALVINGS, effect_scale
from evolutionary_neural_networks.tensors import tree_map

KEY = randomness.key(3)


def _genome(config):
    return GrowingBrain(config).init(KEY, None, None)


def _probe(config, steps=8):
    shape = _dummy_obs(config)
    spatial = randomness.uniform(KEY, (2, steps, *shape.spatial.shape))
    reward = torch.tile(torch.where(torch.arange(steps) % 4 == 3, 20.0, 0.0), (2, 1))
    return BrainObs(
        spatial,
        torch.ones((2, steps, *shape.scalar.shape)),
        torch.zeros((2, steps, *shape.aim_features.shape)),
        reward,
        torch.zeros((2, steps), dtype=torch.bool),
    )


def test_effect_limit_shrinks_noise_and_keeps_structure():
    edits = dict(mut_add_conn=1.0, mut_del_conn=0.0, mut_add_neuron=0.0, mut_del_neuron=0.0)
    config = matter_brain_config(hidden_max=4, init_conns=100, **edits)
    genome, probe = _genome(config), _probe(config)
    free = growing_mutator(config)(KEY, genome, 0.05)
    held = growing_mutator(config, effect=0.02, probe=probe)(KEY, genome, 0.05)
    loose = growing_mutator(config, effect=1e6, probe=probe)(KEY, genome, 0.05)
    tree_map(np.testing.assert_array_equal, free, loose)
    np.testing.assert_array_equal(free["conn_mask"], held["conn_mask"])
    ratio = (held["log_eta"] - genome["log_eta"]) / (free["log_eta"] - genome["log_eta"])
    assert float(ratio) < 0.9
    for name in set(genome) - {"conn_mask", "node_mask"}:
        old = genome["conn_mask"] if name == "w0" else 1.0  # the added link has a weight of its own
        shift, unlimited = (old * (child[name] - genome[name]) for child in (held, free))
        np.testing.assert_allclose(shift, ratio * unlimited, atol=1e-6, err_msg=name)


def test_effect_scale_is_the_largest_within_the_target():
    config = matter_brain_config(hidden_max=4, init_conns=100, hormones=0)
    genome, probe = _genome(config), _probe(config)
    noise = {
        k: 0.05 * randomness.normal(KEY, v.shape)
        for k, v in genome.items()
        if not k.endswith("_mask") and k != "layer_count"
    }

    def effect(scale):
        moved = {k: v + scale * noise[k] if k in noise else v for k, v in genome.items()}
        brain = GrowingBrain(config)

        def life(g, obs):
            return _live(brain, g, obs, randomness.key(0))[1]

        diff = torch.vmap(lambda obs: life(moved, obs) - life(genome, obs))(probe)
        return float(torch.sqrt(torch.mean(diff**2)))

    target = 0.6 * effect(1.0)
    scale = float(effect_scale(config, probe, target)(genome, noise))
    assert scale < 1.0
    assert effect(scale) <= target < effect(2 * scale)
    assert float(effect_scale(config, probe, 1e-12)(genome, noise)) == 0.5**HALVINGS
    rules_only = {"abcde": 10 * noise["abcde"]}
    assert float(effect_scale(config, probe, 1e-12)(genome, rules_only)) == 0.5**HALVINGS


def test_effect_limit_follows_a_widened_genome():
    config = matter_brain_config(hidden_max=4, init_conns=100)
    wide = matter_brain_config(hidden_max=6, init_conns=100)
    genome, probe = upgrade_genome_io(_genome(config), config, wide, KEY), _probe(config)
    from_old, from_new = (growing_mutator(c, effect=0.02, probe=probe)(KEY, genome, 0.05) for c in (config, wide))
    tree_map(np.testing.assert_array_equal, from_old, from_new)


@pytest.mark.parametrize("depth", [0, 1])
def test_effect_limit_shrinks_gate_noise_after_growth(depth):
    config = matter_brain_config(hidden_max=4, init_conns=100, residual_layers=depth)
    limit = effect_scale(config, _probe(config), 0.001)
    grown = replace(config, hidden_max=6, residual_layers=depth + 2)
    genome = upgrade_genome_io(_genome(config), config, grown, KEY)
    assert 0 < limit(genome, {"layer_gate": torch.ones_like(genome["layer_gate"])}) < 1


def test_effect_limit_needs_a_probe():
    with pytest.raises(ValueError, match="probe"):
        growing_mutator(matter_brain_config(), effect=0.1)
