"""Check that the mutation effect limit shrinks noise only, by the largest scale that fits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import _dummy_obs, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.brains.mutate.effect import HALVINGS, effect_scale

KEY = jax.random.PRNGKey(3)


def _genome(config):
    return GrowingBrain(config).init(KEY, None, None)


def _probe(config, steps=8):
    shape = _dummy_obs(config)
    spatial = jax.random.uniform(KEY, (2, steps, *shape.spatial.shape))
    reward = jnp.tile(jnp.where(jnp.arange(steps) % 4 == 3, 20.0, 0.0), (2, 1))
    return BrainObs(
        spatial,
        jnp.ones((2, steps, *shape.scalar.shape)),
        jnp.zeros((2, steps, *shape.aim_features.shape)),
        reward,
        jnp.zeros((2, steps), jnp.bool_),
    )


def test_effect_limit_shrinks_noise_and_keeps_structure():
    edits = dict(mut_add_conn=1.0, mut_del_conn=0.0, mut_add_neuron=0.0, mut_del_neuron=0.0)
    config = matter_brain_config(hidden_max=4, init_conns=100, **edits)
    genome, probe = _genome(config), _probe(config)
    free = growing_mutator(config)(KEY, genome, 0.05)
    held = growing_mutator(config, effect=0.02, probe=probe)(KEY, genome, 0.05)
    loose = growing_mutator(config, effect=1e6, probe=probe)(KEY, genome, 0.05)
    jax.tree.map(np.testing.assert_array_equal, free, loose)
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
    noise = {k: 0.05 * jax.random.normal(KEY, v.shape) for k, v in genome.items() if not k.endswith("_mask")}

    def effect(scale):
        moved = {k: v + scale * noise[k] if k in noise else v for k, v in genome.items()}
        brain = GrowingBrain(config)

        def life(g, obs):
            def step(carry, now):
                action, carry = brain.apply(g, carry, now)
                return carry, action.logits

            return jax.lax.scan(step, brain.initialize_carry(jax.random.PRNGKey(0), None), obs)[1]

        diff = jax.vmap(lambda obs: life(moved, obs) - life(genome, obs))(probe)
        return float(jnp.sqrt(jnp.mean(diff**2)))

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
    jax.tree.map(np.testing.assert_array_equal, from_old, from_new)


def test_effect_limit_needs_a_probe():
    with pytest.raises(ValueError, match="probe"):
        growing_mutator(matter_brain_config(), effect=0.1)
