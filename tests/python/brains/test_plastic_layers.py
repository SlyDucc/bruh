"""Verify local perturbation credit through the complete projected path without changing inherited weights."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.growing.config import add_residual_layers
from evolutionary_neural_networks.brains.io import BrainObs, camera_bank, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.tensors import tree_map

KEY = rng.key(98)


def _brain(**options):
    config = matter_brain_config(
        plastic_layers=True, hidden_max=3, projection_width=options.pop("projection_width", 12), **options
    )
    brain = GrowingBrain(config)
    genome = brain.init(KEY, None, None)
    obs = BrainObs.zeros(config)
    obs = obs.replace(
        scalar=rng.normal(KEY, obs.scalar.shape), camera=rng.normal(KEY, (96,)) if config.camera else None
    )
    return brain, genome, brain.initialize_carry(KEY, None), obs


def test_new_motor_wiring_covers_every_output_but_respects_explicit_counts():
    brain, genome, _, _ = _brain(projection_width=256)
    assert brain.config.init_conns == 13 * 256
    assert genome["conn_mask"][-13:].all() and not genome["conn_mask"][:-13].any()
    assert torch.equal(genome["abcde"][4], torch.ones(brain.m))
    assert not genome["abcde"][:4].any()
    _, sparse, _, _ = _brain(init_conns=17)
    assert sparse["conn_mask"].sum() == 17
    assert matter_brain_config().init_conns == 16


def test_meal_updates_only_previous_exploration_tags_for_all_matrices():
    brain, genome, carry, obs = _brain(residual_layers=2, td_value=True, input_rules=True)
    genome["oja"].zero_()
    genome["log_decay"].fill_(-torch.inf)
    initial = tree_map(torch.clone, genome)
    _, first = brain.apply(genome, carry, obs)
    for name in ("projection", "hidden", "camera"):
        assert not first[name + "_shift"].any()
        assert first[name + "_trace"].any()
    assert first["hidden_trace"].abs().sum((-2, -1)).gt(0).all()
    good, positive = brain.apply(genome, first, obs.replace(reward_delta=torch.tensor(8.0)))
    bad, negative = brain.apply(genome, first, obs.replace(reward_delta=torch.tensor(-8.0)))
    assert not torch.equal(good.logits, bad.logits)
    rate = genome["log_eta"].exp() * torch.tanh(torch.tensor(1.0))
    for name in ("projection", "hidden", "camera"):
        expected = rate * first[name + "_trace"]
        torch.testing.assert_close(positive[name + "_shift"], expected)
        torch.testing.assert_close(negative[name + "_shift"], -expected)
    torch.testing.assert_close(positive["w"] - negative["w"], 2 * rate * first["e"])
    assert not torch.equal(camera_bank(genome, positive), camera_bank(genome, negative))
    torch.testing.assert_close(initial, genome, rtol=0, atol=0)


def test_old_camera_column_gets_credit_after_it_has_disappeared():
    brain, genome, carry, _ = _brain(td_value=True)
    zero = BrainObs.zeros(brain.config)
    cue = zero.replace(camera=torch.zeros_like(zero.camera))
    cue.camera[-3] = 1.0
    _, carry = brain.apply(genome, carry, cue)
    first = carry["projection_trace"][:, -4].clone()
    assert first.abs().sum() > 0
    for _ in range(16):
        _, carry = brain.apply(genome, carry, zero)
    assert not carry["projection_shift"].any()
    _, after = brain.apply(genome, carry, zero.replace(reward_delta=torch.tensor(8.0)))
    expected = 0.1 * torch.tanh(torch.tensor(1.0)) * 0.95**16 * first
    torch.testing.assert_close(after["projection_shift"][:, -4], expected)
    assert not after["projection_shift"][:, -3:-1].any()


def test_empty_and_unused_hidden_layers_do_not_change_actions_or_consume_motor_randomness():
    brain, genome, carry, obs = _brain(residual_layers=0, camera=False)
    deeper = GrowingBrain(replace(brain.config, residual_layers=2))
    padded = add_residual_layers(genome, 2, reserve=True)
    other = deeper.initialize_carry(KEY, None)
    for reward in (0.0, 8.0, -4.0):
        step = obs.replace(reward_delta=torch.tensor(reward))
        action, carry = brain.apply(genome, carry, step)
        replay, other = deeper.apply(padded, other, step)
        torch.testing.assert_close(action.logits, replay.logits, rtol=0, atol=0)
        assert not other["hidden_trace"].any() and not other["hidden_shift"].any()
        assert torch.equal(carry["rng"], other["rng"])


def test_local_updates_freeze_under_the_existing_plasticity_control():
    brain, genome, carry, obs = _brain(td_value=True)
    frozen = learning_off(genome)
    _, carry = brain.apply(frozen, carry, obs)
    plus, a = brain.apply(frozen, carry, obs.replace(reward_delta=torch.tensor(16.0)))
    minus, b = brain.apply(frozen, carry, obs.replace(reward_delta=torch.tensor(-16.0)))
    assert torch.equal(plus.logits, minus.logits)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    for name in ("projection_shift", "hidden_shift", "camera_shift", "td_w"):
        assert not a[name].any()


@pytest.mark.parametrize("camera", [False, True])
def test_local_credit_follows_a_saved_genome_and_packed_wiring(tmp_path, camera):
    brain, genome, carry, obs = _brain(td_value=True, init_conns=16, camera=camera)
    path = save_genome(tmp_path / "brain.npz", genome, brain.config)
    saved, config, _ = load_genome(path)
    assert config == brain.config
    sparse = GrowingBrain(config, float_slots=16)
    packed = sparse.prepare(saved)
    other = sparse.initialize_carry(KEY, None)
    for reward in (0.0, 8.0, 0.0, -1.0):
        step = obs.replace(reward_delta=torch.tensor(reward))
        action, carry = brain.apply(genome, carry, step)
        replay, other = sparse.apply(packed, other, step)
        torch.testing.assert_close(action.logits, replay.logits)
        torch.testing.assert_close(carry["projection_shift"], other["projection_shift"])


def test_mutation_scales_dense_matrices_by_fan_in_without_changing_draws():
    rates = dict.fromkeys(("mut_add_conn", "mut_del_conn", "mut_add_neuron", "mut_del_neuron"), 0.0)
    brain, genome, _, _ = _brain(**rates)
    child = growing_mutator(brain.config)(KEY, genome, 0.05)
    unscaled = growing_mutator(replace(brain.config, plastic_layers=False))(KEY, genome, 0.05)
    for name in ("w0", "layer_w", "input_w"):
        expected = (unscaled[name] - genome[name]) / genome[name].shape[-1] ** 0.5
        torch.testing.assert_close(child[name] - genome[name], expected)
    assert torch.equal(child["log_noise"], unscaled["log_noise"])


def test_delayed_reward_reinforces_the_earlier_motor_direction_on_the_same_input():
    brain, genome, carry, obs = _brain(td_value=True, hormones=0)
    # Give each decision the same underlying features, and let the brain choose its own initial action.
    genome["input_w"].zero_()
    genome["input_bias"].fill_(1.0)
    genome["layer_w"][0].copy_(torch.eye(brain.n_nodes))
    genome["w0"].zero_()
    initial, carry = brain.apply(genome, carry, obs)
    # Later steps add no exploration tags, so the only motor evidence comes from the initial decision.
    genome["log_noise"].fill_(-torch.inf)
    for _ in range(10):
        _, carry = brain.apply(genome, carry, obs)
    plus, _ = brain.apply(genome, carry, obs.replace(reward_delta=torch.tensor(8.0)))
    minus, _ = brain.apply(genome, carry, obs.replace(reward_delta=torch.tensor(-8.0)))
    assert (initial.logits * plus.logits > 0).all()
    assert (initial.logits * minus.logits < 0).all()
