"""Check seasonal playback against the agent's recorded movements and food calendar."""

import json
from dataclasses import asdict, replace
from functools import partial
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, rollout, seasonal_evaluation, steering
from evolutionary_neural_networks.scenarios.foraging.weather import Climate
from evolutionary_neural_networks.viewer import joint, joint_catalog, runs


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


def test_playback_stops_at_a_later_difference(recorded):
    directory, trace = recorded
    trace["track"][1, 5, 0, 9] += 1
    np.savez(directory / "seasonal" / "live.npz", command=trace["actions"], track=trace["track"])
    replay = joint.load(joint_catalog.describe(directory), 1)
    replay.reset_state()
    for _ in range(5):
        replay.step_once()
    with pytest.raises(ValueError, match="after_energy differs at step 6"):
        replay.step_once()


def test_a_damaged_recording_keeps_every_run_listed(recorded, tmp_path):
    directory, trace = recorded
    checkpoint.save(tmp_path / "g0097", checkpoint.initialize(28), 97)
    path = directory / "seasonal" / "live.npz"
    np.savez_compressed(path, command=trace["actions"], track=trace["track"])
    data = bytearray(path.read_bytes())
    with ZipFile(path) as archive:
        entry = archive.getinfo("track.npy")
    name, extra = data[entry.header_offset + 26 : entry.header_offset + 30 : 2], data[entry.header_offset + 28]
    data[entry.header_offset + 30 + name[0] + extra] = 0xFF  # An invalid deflate block raises zlib.error.
    path.write_bytes(data)
    listed = runs.discover([tmp_path])
    assert set(listed) == {str(directory), str(tmp_path / "g0097")}
    assert "Invalid seasonal recording" in listed[str(directory)]["playback_error"]


@pytest.mark.parametrize(("device", "expected"), [("cuda", True), ("cpu", False), (None, False)])
def test_a_recording_without_a_clock_mode_uses_the_clock_of_its_training_device(recorded, device, expected):
    directory, _ = recorded
    manifest = directory / "seasonal" / "manifest.json"
    data = json.loads(manifest.read_text())
    del data["settings"]["climate"]["reciprocal_phase"]
    manifest.write_text(json.dumps(data))
    if device:
        (directory.parent / "manifest.json").write_text(json.dumps(dict(config=dict(arguments=dict(device=device)))))
    assert joint_catalog.describe(directory)["options"]["trial"].climate.reciprocal_phase is expected


def test_continuous_playback_shows_and_checks_the_recorded_pose(tmp_path):
    directory = tmp_path / "g0001"
    agent = replace(checkpoint.initialize(27), steering=torch.linspace(-1, 1, steering.WIDTH))
    seasonal_evaluation.record(directory, agent, 1, climate.Trial(Climate(12), years=1), 170007, 2)
    item = joint_catalog.describe(directory)
    replay = joint.load(item, 1)
    replay.reset_state()
    replay.step_once()
    path = directory / "seasonal" / "live.npz"
    saved = dict(np.load(path))
    assert json.loads(replay.state(-1)[1])["agents"]["pose"] == saved["pose"][1, 0, :, :9].tolist()
    saved["pose"][1, 0, 1, 7] += 0.1
    np.savez(path, **saved)
    with pytest.raises(ValueError, match="pose differs at step 1"):
        joint.load(item, 1)
    np.savez(path, **{**saved, "pose": saved["pose"][..., :9]})
    assert "pose does not match" in joint_catalog.describe(directory)["playback_error"]


def test_an_old_continuous_recording_keeps_its_cell_contacts(tmp_path, monkeypatch):
    directory = tmp_path / "g0001"
    agent = replace(checkpoint.initialize(27), steering=torch.linspace(-1, 1, steering.WIDTH))
    trial = climate.Trial(Climate(24), 1, 16, "ecosystem", map_mix=(0, 1, 1, 0), harvest_every=8)
    monkeypatch.setattr(rollout, "resolve_step", partial(rollout.resolve_step, legacy_cells=True))
    seasonal_evaluation.record(directory, agent, 1, trial, 170007, 2)
    manifest = directory / "seasonal" / "manifest.json"
    data = json.loads(manifest.read_text())
    del data["motion_model"]
    manifest.write_text(json.dumps(data))
    replay = joint.load(joint_catalog.describe(directory), 1)
    assert replay.harvest.legacy_cells
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
