"""Verify inherited camera filters, checkpoint compatibility, and the location of camera inputs."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator

KEY = rng.key(15)


def test_old_128_wide_archive_keeps_weights_and_actions_when_adding_a_camera(tmp_path):
    config = matter_brain_config(projection_width=128, camera=False)
    brain = GrowingBrain(config)
    original = brain.init(KEY, None, None)
    path = save_genome(tmp_path / "archived.npz", original, config)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    metadata = json.loads(str(arrays["meta_json"]))
    del metadata["brain_config"]["GROW_CAMERA"]
    np.savez(path, **{**arrays, "meta_json": json.dumps(metadata)})
    genome, old, _ = load_genome(path, defaults=matter_brain_config())
    assert old == config and genome["input_w"].shape == (128, 201)
    torch.testing.assert_close(genome, original, rtol=0, atol=0)
    new = replace(old, camera=True)
    expanded = upgrade_genome_io(genome, old, new, KEY)
    assert expanded["input_w"].shape == (128, 297)
    assert expanded["layer_w"].shape == (1, 128, 128)
    assert torch.equal(expanded["input_w"][:, :201], original["input_w"])
    assert expanded["camera_filters"].any() and not expanded["input_w"][:, 201:].any()
    camera = GrowingBrain(new)
    a, b = brain.initialize_carry(KEY, None), camera.initialize_carry(KEY, None)
    for key in rng.split(KEY, 4):
        obs = BrainObs.zeros(old).replace(scalar=rng.normal(key, (16,)), reward_delta=torch.tensor(4.0))
        expected, a = brain.apply(genome, a, obs)
        action, b = camera.apply(expanded, b, obs.replace(camera=rng.normal(key, (96,))))
        torch.testing.assert_close(action.logits, expected.logits)
    with pytest.raises(ValueError, match="remove camera"):
        upgrade_genome_io(expanded, new, old, KEY)


def test_camera_mutates_and_is_saved_as_part_of_each_genome(tmp_path):
    config = matter_brain_config()
    parent = GrowingBrain(config).init(KEY, None, None)
    child = growing_mutator(config)(rng.key(33), parent, 0.01)
    weights = child["camera_filters"]
    assert weights.shape == (8, 5) and weights[:, 4].any()
    assert not torch.equal(weights, parent["camera_filters"])
    path = save_genome(tmp_path / "camera.npz", child, config)
    restored, loaded, _ = load_genome(path)
    assert loaded.camera
    torch.testing.assert_close(restored, child, rtol=0, atol=0)
    for broken in (weights[:7], weights.double(), None):
        with pytest.raises(ValueError, match="camera_filters"):
            save_genome(path, {**child, "camera_filters": broken}, config)


def test_camera_projection_reads_all_96_values_and_uses_far_vision_rules():
    config = matter_brain_config(input_rules=True)
    brain = GrowingBrain(config)
    genome = brain.init(KEY, None, None)
    genome["input_w"].zero_()
    genome["input_w"][:96, -96:] = torch.eye(96)
    camera = torch.linspace(0.01, 1, 96)
    obs = BrainObs.zeros(config).replace(camera=camera)
    carry = brain.initialize_carry(KEY, None)
    projected = brain.sense(genome, carry, obs)
    torch.testing.assert_close(projected["pre"][:96], camera.tanh())
    assert not projected["pre"][96:].any()
    assert (projected["groups"][:96] == 0).all()


def test_grid_reaches_every_row_of_the_projection_and_blindness_removes_it():
    config = matter_brain_config(input_rules=True)
    brain = GrowingBrain(config)
    genome = brain.init(KEY, None, None)
    genome["input_w"].zero_()
    genome["input_w"][:, :256] = torch.eye(256)
    grid = torch.linspace(0.001, 1, 256)
    obs = BrainObs.zeros(config).replace(camera_grid=grid)
    carry = brain.initialize_carry(KEY, None)
    projected = brain.sense(genome, carry, obs)
    torch.testing.assert_close(projected["pre"], grid.tanh(), rtol=0, atol=0)
    assert (projected["groups"] == 0).all()
    assert not brain.sense(genome, carry, obs.replace(camera=None))["pre"].any()


def test_archive_before_the_grid_does_not_inherit_it_from_defaults(tmp_path):
    config = matter_brain_config(camera_grid=False, td_value=True)
    brain = GrowingBrain(config)
    original = brain.init(KEY, None, None)
    path = save_genome(tmp_path / "peaks.npz", original, config)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["meta_json"]))
    del meta["brain_config"]["GROW_CAMERA_GRID"]
    np.savez(path, **{**arrays, "meta_json": json.dumps(meta)})
    loaded, saved, _ = load_genome(path, defaults=matter_brain_config())
    assert saved == config and loaded["input_w"].shape == (256, 297)
    new = replace(config, camera_grid=True)
    upgraded = upgrade_genome_io(loaded, config, new, KEY)
    assert not upgraded["input_w"][:, :256].any()
    assert torch.equal(upgraded["input_w"][:, 256:], original["input_w"])
    assert torch.equal(upgraded["td_w0"], original["td_w0"])
    child = growing_mutator(new)(rng.key(33), upgraded, 0.01)
    assert child["input_w"][:, :256].any()
    with pytest.raises(ValueError, match="remove camera grid"):
        upgrade_genome_io(upgraded, new, config, KEY)
