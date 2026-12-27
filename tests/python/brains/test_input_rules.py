"""Check the opt-in learning rule per kind of input (`GROW_INPUT_RULES`)."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import _dummy_obs, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain, add_input_rules, learning_off
from evolutionary_neural_networks.brains.growing.config import input_groups
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.brains.mutate.crossover import crossover_growing

KEY = randomness.key(3)
SALIENCE = dict(salience_far_heads=3, salience_near_heads=2, retina_out_channels=4)


def _life(config, genome, steps=24, *, slots=0, reward=20.0):
    """Return the logits and the final carry of one life on varied observations."""
    brain = GrowingBrain(config, float_slots=slots)
    genome = brain.prepare(genome)
    shape = _dummy_obs(config)

    carry = brain.initialize_carry(KEY, None)
    logits = []
    for t in range(steps):
        noise = randomness.uniform(randomness.fold_in(KEY, t), shape.spatial.shape)
        obs = shape.replace(
            spatial=noise,
            scalar=torch.sin(t + torch.arange(shape.scalar.shape[0])),
            reward_delta=torch.tensor(reward if t % 4 == 3 else 0.0),
        )
        action, carry = brain.apply(genome, carry, obs)
        logits.append(action.logits)
    return torch.stack(logits), carry


def _genome(config):
    return GrowingBrain(config).init(KEY, None, None)


@pytest.mark.parametrize("inputs", [{}, SALIENCE, dict(inherit_decay=True)])
def test_sparse_learning_matches_dense(inputs):
    config = matter_brain_config(hidden_max=4, init_conns=40, input_rules=True, **inputs)
    genome = _genome(config)
    genome["rule_offset"] = 0.5 * randomness.normal(KEY, genome["rule_offset"].shape)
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
    config = matter_brain_config(hidden_max=4, input_rules=True, projection_width=0, **inputs)
    brain = GrowingBrain(config)
    groups = np.asarray(input_groups(config))
    assert groups.shape == (brain.n_nodes,)
    assert (groups[brain.n_in :] == 4).all() and (groups[: brain.n_in] < 4).all()
    assert (groups[brain.n_in - config.scalar_inputs : brain.n_in] == 3).all()


@pytest.mark.parametrize("inputs", [{}, SALIENCE, dict(retina=False)])
def test_groups_match_the_senses_they_name(inputs):
    """Change one sense at a time and check the group of every brain input that moves."""
    config = matter_brain_config(hidden_max=4, input_rules=True, projection_width=0, **inputs)
    brain, genome = GrowingBrain(config), _genome(config)
    groups = np.asarray(input_groups(config))
    zero = _dummy_obs(config)
    base = zero.replace(spatial=randomness.uniform(KEY, zero.spatial.shape), aim_features=zero.aim_features + 0.2)

    def moved(obs):
        pre = [brain.apply(genome, brain.initialize_carry(KEY, None), o)[1]["last_pre"] for o in (base, obs)]
        return set(groups[np.asarray(pre[0] != pre[1])])

    near_cells, far_cells = base.spatial.chunk(2)
    assert moved(base.replace(spatial=torch.cat((near_cells, far_cells * 0.5)))) == {0}
    # Salience heads encode the aimed cell against the mean of the near cells.
    near = {1, 2} if inputs is SALIENCE else {1}
    assert moved(base.replace(spatial=torch.cat((near_cells * 0.5, far_cells)))) == near
    assert moved(base.replace(aim_features=base.aim_features + 0.3)) == ({2} if inputs is SALIENCE else set())
    assert moved(base.replace(scalar=base.scalar + 1.0)) == {3}


def test_an_offset_changes_only_links_from_its_group():
    config = matter_brain_config(hidden_max=4, hormones=0, input_rules=True, init_conns=200, projection_width=0)
    genome = _genome(config)
    base = _life(config, genome, 1)[1]["e"]
    genome["rule_offset"][3] = 1.0
    moved = np.abs(np.asarray(_life(config, genome, 1)[1]["e"] - base)).max(axis=0) > 0
    assert moved.any() and set(np.asarray(input_groups(config))[moved]) == {3}


def test_offsets_survive_widening_mutation_and_crossover():
    old = matter_brain_config(hidden_max=4, input_rules=True)
    new = matter_brain_config(hidden_max=6, input_rules=True)
    genome = _genome(old)
    genome["rule_offset"] = randomness.normal(KEY, genome["rule_offset"].shape)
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


def test_learning_off_keeps_inherited_weights():
    config = matter_brain_config(hidden_max=4, input_rules=True)
    genome = learning_off(_genome(config))
    np.testing.assert_allclose(_life(config, genome)[1]["w"], genome["w0"] * genome["conn_mask"], atol=1e-6)
