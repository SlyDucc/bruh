"""Verify that a wider training founder preserves the source policy and its replay layout."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, lineage, seasonal, steering
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.foraging.weather import Climate


def _legacy(path):
    config = matter_brain_config(camera_grid=False)
    genome = GrowingBrain(config).init(randomness.key(31), None, None)
    bare = save_genome(path / "legacy.npz", genome, config)
    agent = checkpoint.initialize(0, bare)
    return replace(
        agent,
        weights=torch.linspace(-0.4, 0.4, len(agent.weights)),
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        steering=torch.linspace(-0.2, 0.2, steering.WIDTH),
    )


def test_training_adds_zero_columns_and_replay_uses_the_saved_size(tmp_path):
    old = _legacy(tmp_path)
    path = tmp_path / "start"
    checkpoint.save(path, old, 0)
    original = checkpoint.fingerprints(path)
    args = ["--start", str(path), "--out", str(tmp_path / "new")]
    same = seasonal._founder(seasonal.parse_args([*args, "--no-camera-grid"]))
    assert not same.brain.config.camera_grid
    assert torch.equal(same.genome["input_w"], old.genome["input_w"])
    new = seasonal._founder(seasonal.parse_args(args))
    assert new.brain.config.camera_grid
    assert torch.equal(new.genome["input_w"][:, 256:], old.genome["input_w"])
    assert not new.genome["input_w"][:, :256].any()
    assert torch.equal(new.weights, old.weights) and torch.equal(new.steering, old.steering)
    trial = climate.Trial(Climate(12), years=1)
    before = climate.collect(same, trial, 52, 2)
    after = climate.collect(new, trial, 52, 2)
    for field in ("actions", "track", "target"):
        assert (before[field] == after[field]).all()
    assert checkpoint.fingerprints(path) == original
    assert checkpoint.initialize(0, path).brain.projection_inputs == 297
    family = lineage.Family.sample(new, 485, 3)
    assert family.brains["input_w"][1:, :, :256].any()
    child = family.member(1)
    checkpoint.save(tmp_path / "child", child, 1)
    loaded = checkpoint.initialize(0, tmp_path / "child")
    assert loaded.brain.projection_inputs == 553
    assert torch.equal(child.genome["input_w"], loaded.genome["input_w"])
    with pytest.raises(ValueError, match="remove the grid"):
        checkpoint.with_camera_grid(loaded, False)
