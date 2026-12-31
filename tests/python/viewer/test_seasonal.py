"""Check seasonal playback against the agent's recorded movements and food calendar."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate
from evolutionary_neural_networks.scenarios.foraging.weather import Climate
from evolutionary_neural_networks.viewer import joint, joint_catalog


@pytest.fixture(params=[False, True], ids=["legacy", "live"])
def recorded(tmp_path, request):
    directory = tmp_path / "g0096"
    agent = checkpoint.initialize(27)
    checkpoint.save(directory, agent, 96)
    weather = Climate(12, dynamic_shelter=request.param, heat_model="legacy")
    episode = climate.Trial(weather, years=2, crop_range=(20, 80))
    track = climate.collect(agent, episode, 170007, 2)
    meta = dict(
        settings=asdict(episode), seed=170007, count=2, fields=climate.FIELDS, source=checkpoint.fingerprints(directory)
    )
    for key in ("heat_model", "insulation", "wind_speed", "max_shiver", "heat_per_energy"):
        del meta["settings"]["climate"][key]
    if not request.param:
        del meta["settings"]["climate"]["dynamic_shelter"]
    folder = directory / "seasonal"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(meta))
    np.savez(folder / "live.npz", command=track["actions"], track=track["track"])
    return directory, track


def test_recording_uses_the_original_key_and_plant_and_crop_values(recorded):
    directory, track = recorded
    item = joint_catalog.describe(directory)
    assert item["generation"] == 96 and item["preview_type"] == "recorded"
    assert item["world_seeds"] == [170007, 170008]
    assert item["season_steps"] == 12 and item["steps"] == 24 and item["spawn"] == "random"
    replay = joint.load(item, 1)
    replay.reset_state()
    initial = replay.state(-1)[1]
    assert json.loads(initial)["foraging"]["food_values"] == dict(seed=20, fruit=80, plant=-1)
    for i in range(replay.limit):
        replay.step_once()
        assert torch.equal(replay._state.bodies.pos[0], torch.from_numpy(track["track"][1, i, :, 6:9]))
        if i == 2:
            assert json.loads(replay.state(-1)[1])["foraging"]["food_values"] == dict(seed=80, fruit=20, plant=-1)
    assert replay.status()["paused"] and replay.status()["step"] == 24
    replay.reset_state()
    assert replay.state(-1)[1] == initial


def test_bad_recording_cannot_be_misrepresented_as_playback(recorded):
    directory, trace = recorded
    item = joint_catalog.describe(directory)
    folder = directory / "seasonal"
    trace["track"][1, 0, 1, 9] += 1
    np.savez(folder / "live.npz", command=trace["actions"], track=trace["track"])
    with pytest.raises(ValueError, match="after_energy differs at step 1"):
        joint.load(item, 1)
    manifest = folder / "manifest.json"
    data = json.loads(manifest.read_text())
    data["source"]["values.npz"] = "mismatch"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="another checkpoint"):
        joint.load(item, 1)


def test_incomplete_seasonal_recording_stays_visible_without_an_example_fallback(recorded):
    directory, _ = recorded
    (directory / "seasonal" / "live.npz").unlink()
    item = joint_catalog.describe(directory)
    assert item["preview_type"] == "unavailable"
    with pytest.raises(joint.UnsupportedCheckpoint, match="seasonal recording"):
        joint.load(item, 0)
