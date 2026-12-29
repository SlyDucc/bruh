"""Check discovery, playback, and the per-frame food totals of recorded holdout worlds."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.viewer import runs
from evolutionary_neural_networks.viewer.replay import RecordedForaging
from evolutionary_neural_networks.viewer.training import TrainingViewer


def _write(directory, *worlds):
    commands = {str(HOLDOUT_SEED_BASE + i): world for i, world in enumerate(worlds)}
    np.savez_compressed(directory / runs.RECORDING, **commands)
    return runs.discover([directory])[str(directory)]


def _snapshot(sim):
    return json.loads(sim.state()[1])


def test_recorded_meal_and_reset(tmp_path):
    # Slot zero faces a seed after the turn, so a replay that shifts the eat command misses the meal.
    commands = np.zeros((3, 2, 13), dtype=np.int8)
    commands[:, 0] = [
        [0, 0, 0, 1, 0, -1, -1, 0, 1, 0, 0, 0, 0],
        [-1, 0, 0, 1, -1, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    ]
    sim = RecordedForaging(_write(tmp_path, commands), 0)
    sim.reset_state()
    first = _snapshot(sim)
    assert sim.info()["num_agents"] == 2 and sim.status()["paused"]
    assert first["foraging"]["meals"] == [0, 0]
    sim.control({"action": "resume"})
    sim.step_once()
    sim.step_once()
    before = _snapshot(sim)
    assert before["foraging"]["meals"] == [0, 0]
    sim.step_once()
    after = _snapshot(sim)
    assert sim.status()["paused"] and after["step"] == sim.status()["episode_steps"] == len(commands)
    assert after["foraging"]["cells"] == before["foraging"]["cells"] - 1
    assert after["foraging"]["meals"] == [1, 0]
    gain = after["agents"]["energy"][0] - before["agents"]["energy"][0]
    assert after["foraging"]["score"] == pytest.approx([gain, 0], abs=0.01)
    sim.step_once()
    assert _snapshot(sim) == after
    sim.reset_state()
    assert _snapshot(sim) == first


def test_training_viewer_loads_only_the_selected_world(tmp_path):
    first = np.zeros((3, 2, 13), dtype=np.int8)
    item = _write(tmp_path, first, first[:1])
    home = Mock()
    home.status.return_value = {"step": 7}
    viewer = TrainingViewer(home)
    viewer.runs = runs.Runs(tmp_path, tmp_path / "missing")
    run = next(r for r in viewer.control({"action": "runs"})["runs"] if r["id"] == item["id"])
    assert run["recording"] and run["checkpoint"] is None and run["seeds"] == 2
    with pytest.raises(ValueError, match="world"):
        viewer.control(dict(action="replay", id=item["id"], index=2))
    with pytest.raises(ValueError, match="checkpoint"):
        viewer.control(dict(action="train", stage="stage1", gens=1, seed=1, from_run=item["id"]))
    try:
        viewer.control(dict(action="replay", id=item["id"], index=1))
        assert viewer.info()["seed"] == HOLDOUT_SEED_BASE + 1
        assert viewer.info()["replay"] == dict(id=item["id"], index=1, recording=True, steps=1)
        viewer.control(dict(action="unlimited", enabled=True))
        assert viewer.status()["episode_steps"] == 1
        assert viewer.control(dict(action="leave_replay"))["step"] == 7
        assert viewer.sim is home
    finally:
        viewer.stop()


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 2, 13), dtype=np.int8),
        np.zeros((1, 0, 13), dtype=np.int8),
        np.zeros((1, 2, 12), dtype=np.int8),
        np.zeros((1, 2, 13), dtype=np.float32),
        np.full((1, 2, 13), 2, dtype=np.int8),
        np.array([object()], dtype=object),
    ],
)
def test_malformed_commands_fail_before_playback(tmp_path, bad):
    item = _write(tmp_path, bad)
    with pytest.raises(ValueError):
        RecordedForaging(item, 0)


def test_discovery_skips_missing_seeds_and_links(tmp_path):
    path = tmp_path / runs.RECORDING
    commands = np.zeros((2, 2, 13), dtype=np.int8)
    np.savez(path, **{str(HOLDOUT_SEED_BASE + 1): commands})
    assert str(tmp_path) not in runs.discover([tmp_path])
    _write(tmp_path, commands)
    saved = path.rename(tmp_path / "other.npz")
    path.symlink_to(saved)
    assert str(tmp_path) not in runs.discover([tmp_path])
