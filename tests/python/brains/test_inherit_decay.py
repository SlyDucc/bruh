"""Check decay toward inherited weights (`inherit_decay`) in the dense and sparse float brains."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import _dummy_obs, load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config

KEY = randomness.key(3)
FADE = matter_brain_config(hidden_max=4, init_conns=40)
KEEP = matter_brain_config(hidden_max=4, init_conns=40, inherit_decay=True)


def _genome(**genes):
    genome = GrowingBrain(FADE).init(KEY, None, None)
    return {**genome, **{name: torch.full_like(genome[name], value) for name, value in genes.items()}}


def _life(config, genome, rewards, slots=0, field="w"):
    """Return the logits of one life and one carry field (the weights by default) after each step."""
    brain = GrowingBrain(config, float_slots=slots)
    genome = brain.prepare(genome)
    shape = _dummy_obs(config)
    aim = torch.ones_like(shape.aim_features)

    carry = brain.initialize_carry(KEY, None)
    logits, values = [], []
    for t, reward in enumerate(torch.as_tensor(rewards, dtype=torch.float32)):
        spatial = randomness.uniform(randomness.fold_in(KEY, t), shape.spatial.shape)
        obs = shape.replace(
            spatial=spatial, scalar=torch.ones_like(shape.scalar), aim_features=aim, reward_delta=reward
        )
        action, carry = brain.apply(genome, carry, obs)
        logits.append(action.logits)
        values.append(carry[field])
    return torch.stack(logits), torch.stack(values)


def test_weights_stay_inherited_without_a_learning_signal():
    genome = _genome(log_decay=np.log(0.1), oja=0.0)
    born = genome["w0"] * genome["conn_mask"]
    quiet = np.zeros(40)
    np.testing.assert_array_equal(_life(KEEP, genome, quiet)[1][-1], born)
    np.testing.assert_allclose(_life(FADE, genome, quiet)[1][-1], born * 0.9**40, atol=1e-6)


def test_learned_change_fades_back_to_inherited_weights():
    genome = _genome(log_decay=np.log(0.1), logit_trace=-20.0, oja=0.0)
    rewards = np.zeros(80)
    rewards[1] = 60.0
    weights = _life(KEEP, genome, rewards)[1]
    born = genome["w0"] * genome["conn_mask"]
    change = (weights - born).abs().amax(dim=(1, 2)).numpy()
    assert change[1] > 0.01
    np.testing.assert_allclose(change[2:12], change[1] * 0.9 ** np.arange(1, 11), rtol=1e-3)
    assert change[-1] < 0.001 * change[1]


@pytest.mark.parametrize("retina", [{}, {"retina_evolve": True}])
def test_retina_weights_fade_back_to_inherited_values(retina):
    keep, fade = replace(KEEP, **retina), replace(FADE, **retina)
    genome = GrowingBrain(fade).init(KEY, None, None)
    genome["ret_log_decay"] = torch.full_like(genome["ret_log_decay"], np.log(0.1))
    genome["ret_logit_trace"] = torch.full_like(genome["ret_logit_trace"], -20.0)
    rewards = np.zeros(80)
    np.testing.assert_array_equal(_life(keep, genome, rewards, field="ret_w")[1][-1], genome["ret_w0"])
    np.testing.assert_allclose(
        _life(fade, genome, rewards, field="ret_w")[1][-1], genome["ret_w0"] * 0.9**80, atol=1e-6
    )
    rewards[1] = 60.0
    change = (_life(keep, genome, rewards, field="ret_w")[1] - genome["ret_w0"]).abs().amax(dim=(1, 2))
    assert change[1] > 0.01 and change[-1] < 0.001 * change[1]


@pytest.mark.parametrize("oja", [0.0, 0.1])
def test_sparse_matches_dense(oja):
    genome = _genome(log_decay=np.log(0.05), oja=oja)
    rewards = np.tile([0.0, 60.0, -25.0, 0.0], 6)
    logits, dense = _life(KEEP, genome, rewards)
    other, sparse = _life(KEEP, genome, rewards, slots=64)
    syn = GrowingBrain(KEEP, float_slots=64).prepare(genome)["syn"]
    np.testing.assert_allclose(logits, other, atol=1e-4)
    np.testing.assert_allclose(dense[:, syn["dst"], syn["src"]] * syn["on"], sparse, atol=1e-4)


def test_learning_off_freezes_weights():
    genome = learning_off(_genome())
    weights = _life(KEEP, genome, np.full(8, 60.0))[1]
    np.testing.assert_array_equal(weights[-1], genome["w0"] * genome["conn_mask"])


@pytest.mark.parametrize("wiring", [{"synapse_levels": 8}, {"lifetime_rigl": True}])
def test_refuses_unsupported_wiring(wiring):
    with pytest.raises(ValueError, match="GROW_INHERIT_DECAY"):
        matter_brain_config(inherit_decay=True, **wiring)


def test_saved_genome_keeps_the_option(tmp_path):
    assert not matter_brain_config().inherit_decay
    path = save_genome(tmp_path / "g.npz", _genome(), KEEP)
    assert load_genome(path)[1] == KEEP
