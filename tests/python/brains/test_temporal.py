"""Check temporal credit, its timing, and compatibility with existing growing brain checkpoints."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain, td_off
from evolutionary_neural_networks.brains.growing.temporal import DISCOUNT, TRACE_DECAY, learning_feedback
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate.crossover import growing_crosser

KEY = rng.key(203)


def _setup(**options):
    config = matter_brain_config(td_value=True, projection_width=8, **options)
    brain = GrowingBrain(config)
    genome = brain.init(KEY, None, None)
    return brain, genome, brain.initialize_carry(KEY, None), BrainObs.zeros(config)


def test_first_observation_seeds_critic_without_learning_from_before_birth():
    brain, genome, carry, obs = _setup()
    genome["td_w0"][0] = 1.0
    obs = obs.replace(reward_delta=torch.tensor(40.0))
    signal = brain.sense(genome, carry, obs)
    assert signal["m"] == 0
    _, after = brain.apply(genome, carry, obs)
    assert torch.equal(after["td_w"], genome["td_w0"])
    assert torch.equal(after["td_trace"], after["td_previous"])
    assert after["td_trace"][0] == 1


def test_prediction_error_precedes_reward_and_changes_sign_when_expected_reward_is_absent():
    brain, genome, carry, blank = _setup()
    genome["td_w0"][-1] = 0.7
    cue = blank.replace(camera=torch.zeros_like(blank.camera))
    cue.camera[-1] = 1.0
    _, before = brain.apply(genome, carry, blank)
    toward = brain.sense(genome, before, cue)
    expected = torch.tanh(torch.tensor(0.7))
    torch.testing.assert_close(toward["m"], torch.tanh(DISCOUNT * expected))
    _, prior = brain.apply(genome, carry, cue)
    away = brain.sense(genome, prior, blank)
    torch.testing.assert_close(away["m"], -torch.tanh(expected))
    assert toward["m"] > 0 and away["m"] < 0
    assert brain.sense(td_off(genome), before, cue)["m"] == 0


def test_delayed_reward_changes_an_old_cue_and_excludes_the_new_cue():
    brain, genome, carry, blank = _setup()
    first = blank.replace(camera=torch.zeros_like(blank.camera))
    first.camera[-1] = 1.0
    _, carry = brain.apply(genome, carry, first)
    for _ in range(12):
        _, carry = brain.apply(genome, carry, blank)
    assert carry["td_trace"][-1] == pytest.approx(TRACE_DECAY**12)
    assert not carry["td_w"].any()
    meal = blank.replace(reward_delta=torch.tensor(8.0), camera=torch.zeros_like(blank.camera))
    meal.camera[-2] = 1.0
    signal, _, learned = learning_feedback(brain.config, genome, carry, meal)
    assert signal == pytest.approx(torch.tanh(torch.tensor(1.0)))
    assert learned["td_w"][-1] > 0 and learned["td_w"][-2] == 0
    assert not genome["td_w0"].any()
    # After learning, the original cue has value on a transition with no immediate reward.
    _, after = brain.apply(genome, carry, meal)
    assert brain.sense(genome, after, first)["m"] > 0


@pytest.mark.parametrize("camera", [False, True])
def test_value_archive_and_growth_keep_value_inputs_aligned(tmp_path, camera):
    brain, genome, _, _ = _setup(camera=camera)
    genome["td_w0"].copy_(rng.normal(KEY, genome["td_w0"].shape))
    path = save_genome(tmp_path / "value.npz", genome, brain.config)
    saved, config, _ = load_genome(path)
    assert config == brain.config
    bigger = replace(config, scalar_inputs=20, n_outputs=14, hidden_max=96, camera=True)
    expanded = upgrade_genome_io(saved, config, bigger, KEY)
    cut = 1 + 54 * 10 + config.scalar_inputs
    torch.testing.assert_close(expanded["td_w0"][:cut], genome["td_w0"][:cut])
    assert not expanded["td_w0"][cut : cut + 4].any()
    if camera:
        torch.testing.assert_close(expanded["td_w0"][-96:], genome["td_w0"][-96:])
    else:
        assert not expanded["td_w0"][-96:].any()


def test_value_head_inheritance_and_unambiguous_checkpoint_settings(tmp_path):
    brain, genome, _, _ = _setup()
    other = {**genome, "td_w0": torch.ones_like(genome["td_w0"])}
    child = growing_crosser(brain.config)(KEY, genome, other)
    assert any(torch.equal(child["td_w0"], parent["td_w0"]) for parent in (genome, other))
    with pytest.raises(ValueError, match="td_w0"):
        save_genome(tmp_path / "bad.npz", {**genome, "td_w0": torch.zeros(3)}, brain.config)
    with pytest.raises(ValueError, match="value genes"):
        save_genome(tmp_path / "bad.npz", genome, replace(brain.config, td_value=False))
