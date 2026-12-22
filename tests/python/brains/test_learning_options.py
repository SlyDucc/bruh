"""Check the opt-in inherited decay, rules per kind of input, and mutation effect limit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import _dummy_obs, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain, add_input_rules, learning_off
from evolutionary_neural_networks.brains.growing.config import input_groups
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.brains.mutate.crossover import crossover_growing
from evolutionary_neural_networks.brains.mutate.effect import HALVINGS, effect_scale

KEY = jax.random.PRNGKey(3)
SALIENCE = dict(salience_far_heads=3, salience_near_heads=2, retina_channels=4)


def _life(config, genome, steps=24, *, slots=0, reward=20.0):
    """Return the logits and the final carry of one life on varied observations."""
    brain = GrowingBrain(config, float_slots=slots)
    genome = brain.prepare(genome)
    shape = _dummy_obs(config)

    def step(carry, t):
        noise = jax.random.uniform(jax.random.fold_in(KEY, t), shape.spatial.shape)
        obs = shape.replace(
            spatial=noise,
            scalar=jnp.sin(t + jnp.arange(shape.scalar.shape[0])),
            reward_delta=jnp.where(t % 4 == 3, reward, 0.0),
        )
        action, carry = brain.apply(genome, carry, obs)
        return carry, action.logits

    carry, logits = jax.lax.scan(step, brain.initialize_carry(KEY, None), jnp.arange(steps))
    return logits, carry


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


def test_inherited_decay_keeps_inherited_weights():
    """With no learning signal, weights leave their inherited values only when they decay toward zero."""
    fade = matter_brain_config(hidden_max=4, hormones=0)
    keep = matter_brain_config(hidden_max=4, hormones=0, inherit_decay=True)
    genome = _genome(fade)
    genome = {**genome, "log_decay": jnp.log(jnp.float32(0.1)), "log_eta": jnp.float32(-30.0)}
    born = genome["w0"] * genome["conn_mask"]
    np.testing.assert_allclose(_life(keep, genome)[1]["w"], born, atol=1e-5)
    assert float(jnp.abs(_life(fade, genome)[1]["w"]).max()) < 0.2 * float(jnp.abs(born).max())


@pytest.mark.parametrize("options", [dict(inherit_decay=True), dict(input_rules=True)])
@pytest.mark.parametrize("inputs", [{}, SALIENCE])
def test_sparse_learning_matches_dense_with_options(options, inputs):
    config = matter_brain_config(hidden_max=4, init_conns=40, **options, **inputs)
    genome = {**_genome(config), "log_decay": jnp.log(jnp.float32(0.05))}
    if config.input_rules:
        genome["rule_offset"] = 0.5 * jax.random.normal(KEY, genome["rule_offset"].shape)
    dense, a = _life(config, genome)
    sparse, b = _life(config, genome, slots=64)
    np.testing.assert_allclose(dense, sparse, atol=1e-4)
    syn = GrowingBrain(config, float_slots=64).prepare(genome)["syn"]
    np.testing.assert_allclose(a["w"][syn["dst"], syn["src"]] * syn["on"], b["w"], atol=1e-4)


def test_zero_offsets_learn_like_the_shared_rule():
    shared = matter_brain_config(hidden_max=4)
    split = matter_brain_config(hidden_max=4, input_rules=True)
    genome = _genome(shared)
    np.testing.assert_allclose(_life(shared, genome)[0], _life(split, add_input_rules(genome))[0], atol=1e-6)


@pytest.mark.parametrize("inputs", [{}, SALIENCE, dict(retina=False)])
def test_groups_cover_every_source(inputs):
    config = matter_brain_config(hidden_max=4, input_rules=True, **inputs)
    brain = GrowingBrain(config)
    groups = np.asarray(input_groups(config))
    assert groups.shape == (brain.n_nodes,)
    assert (groups[brain.n_in :] == 4).all() and (groups[: brain.n_in] < 4).all()
    assert (groups[brain.n_in - config.scalar_inputs : brain.n_in] == 3).all()


def test_an_offset_changes_only_links_from_its_group():
    config = matter_brain_config(hidden_max=4, hormones=0, input_rules=True, init_conns=200)
    genome = _genome(config)
    # Two steps: the first writes the traces, the second turns them into weights.
    base = _life(config, genome, 1)[1]["e"]
    genome["rule_offset"] = genome["rule_offset"].at[3].set(1.0)
    moved = np.abs(np.asarray(_life(config, genome, 1)[1]["e"] - base)).max(axis=0) > 0
    assert moved.any() and set(np.asarray(input_groups(config))[moved]) == {3}


def test_offsets_survive_widening_mutation_and_crossover():
    old = matter_brain_config(hidden_max=4, input_rules=True)
    new = matter_brain_config(hidden_max=6, input_rules=True)
    genome = _genome(old)
    genome["rule_offset"] = jax.random.normal(KEY, genome["rule_offset"].shape)
    wide = upgrade_genome_io(genome, old, new, KEY)["rule_offset"]
    np.testing.assert_array_equal(wide[..., :4], genome["rule_offset"][..., :4])
    np.testing.assert_array_equal(wide[..., 6:], genome["rule_offset"][..., 4:])
    assert not wide[..., 4:6].any()
    child = growing_mutator(old)(KEY, genome, 0.05)
    assert child["rule_offset"].shape == genome["rule_offset"].shape
    assert (child["rule_offset"] != genome["rule_offset"]).any()
    mixed = crossover_growing(KEY, genome, child)["rule_offset"]
    from_child = np.asarray(mixed == child["rule_offset"]).all(axis=(0, 1))
    from_parent = np.asarray(mixed == genome["rule_offset"]).all(axis=(0, 1))
    assert (from_child | from_parent).all()


def test_learning_off_holds_with_both_options():
    config = matter_brain_config(hidden_max=4, inherit_decay=True, input_rules=True)
    genome = learning_off(_genome(config))
    np.testing.assert_allclose(_life(config, genome)[1]["w"], genome["w0"] * genome["conn_mask"], atol=1e-6)


@pytest.mark.parametrize("wiring", [dict(synapse_levels=8), dict(lifetime_rigl=True)])
def test_inherited_decay_refuses_unsupported_wiring(wiring):
    with pytest.raises(ValueError, match="GROW_INHERIT_DECAY"):
        matter_brain_config(inherit_decay=True, **wiring)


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


def test_effect_limit_needs_a_probe():
    with pytest.raises(ValueError, match="probe"):
        growing_mutator(matter_brain_config(), effect=0.1)
