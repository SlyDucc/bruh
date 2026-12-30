"""Check discovery, playback, and the per-frame food totals of recorded holdout worlds."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evaluation.foraging import HOLDOUT_SEED_BASE
from evolutionary_neural_networks.scenarios.foraging.recording import write_recording
from evolutionary_neural_networks.viewer import runs
from evolutionary_neural_networks.viewer.replay import RecordedForaging
from evolutionary_neural_networks.viewer.training import TrainingViewer


def _write(directory, *worlds, **settings):
    commands = {str(HOLDOUT_SEED_BASE + i): world for i, world in enumerate(worlds)}
    np.savez_compressed(directory / runs.RECORDING, **settings, **commands)
    return runs.discover([directory])[str(directory)]


def _snapshot(sim):
    return json.loads(sim.state()[1])


def _seed_meal():
    # Slot zero faces a seed after the turn, so a replay that shifts the eat command misses the meal.
    commands = np.zeros((3, 2, 13), dtype=np.int8)
    commands[:, 0] = [
        [0, 0, 0, 1, 0, -1, -1, 0, 1, 0, 0, 0, 0],
        [-1, 0, 0, 1, -1, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    ]
    return commands


@pytest.mark.parametrize(("interval", "stage"), [(0, "stage1"), (2, "stage2")])
def test_discover_and_play_a_recording_from_the_benchmark_writer(tmp_path, interval, stage):
    write_recording(tmp_path, {str(HOLDOUT_SEED_BASE): _seed_meal()}, density=0.05, interval=interval)
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert item["stage"] == stage and item["seeds"] == 1
    sim = RecordedForaging(item, 0)
    sim.reset_state()
    assert sim.status()["episode_steps"] == 3
    with np.load(tmp_path / "foraging-replay.npz") as archive:
        assert archive["extra_food_density"] == 0.05
        assert archive["plant_energy"] == -1.0
        assert archive["fruit_decays_to_seed"]
        assert archive.get("food_interval", 0) == interval


def test_recorded_meal_and_reset(tmp_path):
    commands = _seed_meal()
    sim = RecordedForaging(_write(tmp_path, commands), 0)
    sim.reset_state()
    first = _snapshot(sim)
    assert sim.info()["num_agents"] == 2 and sim.status()["paused"]
    assert first["foraging"]["meals"] == [0, 0]
    assert first["foraging"]["energy_delta"] == [0, 0]
    sim.control({"action": "resume"})
    sim.step_once()
    sim.step_once()
    before = _snapshot(sim)
    assert before["foraging"]["meals"] == [0, 0]
    assert before["foraging"]["energy_delta"][0] < 0
    sim.step_once()
    after = _snapshot(sim)
    assert sim.status()["paused"] and after["step"] == sim.status()["episode_steps"] == len(commands)
    assert after["foraging"]["cells"] == before["foraging"]["cells"] - 1
    assert after["foraging"]["meals"] == [1, 0]
    gain = after["agents"]["energy"][0] - before["agents"]["energy"][0]
    assert after["foraging"]["score"] == pytest.approx([gain, 0], abs=0.01)
    assert after["foraging"]["energy_delta"][0] == after["foraging"]["score"][0]
    sim.step_once()
    assert _snapshot(sim) == after
    sim.reset_state()
    assert _snapshot(sim) == first


@pytest.mark.parametrize("settings", [{}, {"fruit_decays_to_seed": False}, {"fruit_decays_to_seed": True}])
def test_recording_keeps_the_original_fruit_cycle(tmp_path, settings):
    sim = RecordedForaging(_write(tmp_path, _seed_meal(), **settings), 0)
    sim.reset_state()
    chem = sim._chem
    fruit = chem.names.index("fruit")
    decay = settings.get("fruit_decays_to_seed", False)
    assert bool(chem.emit_chance[fruit].any()) == (not decay)
    site = (7, 1, 7)
    sim.initial.cells.material[site] = fruit
    sim.initial.cells.age[site] = int(chem.max_age[fruit]) - 1
    sim.step_once()
    assert sim._state.cells.material[site] == chem.names.index("seed" if decay else "rot")


@pytest.mark.parametrize("value", [1, 0.0, "False", [True]])
def test_invalid_recorded_fruit_decay(tmp_path, value):
    item = _write(tmp_path, _seed_meal(), fruit_decays_to_seed=value)
    with pytest.raises(ValueError, match="fruit_decays_to_seed"):
        RecordedForaging(item, 0)


def test_recording_changes_food_before_the_next_bite_and_resets_to_the_initial_values(tmp_path):
    commands = _seed_meal()
    item = _write(tmp_path, commands, food_interval=2)
    assert item["stage"] == "stage2" and item["seeds"] == 1
    sim = RecordedForaging(item, 0)
    sim.reset_state()
    original = _snapshot(sim)
    assert original["foraging"]["food_values"] == {"seed": 40, "plant": -1, "fruit": 60}
    sim.step_once()
    sim.step_once()
    assert _snapshot(sim)["foraging"]["food_values"] == {"seed": 60, "plant": -1, "fruit": 40}
    sim.step_once()
    after = _snapshot(sim)["foraging"]
    assert after["meals"] == [1, 0] and 49 < after["energy_delta"][0] < 52
    sim.reset_state()
    assert _snapshot(sim) == original


@pytest.mark.parametrize("interval", [0, -1, 1.25, True, [5]])
def test_invalid_recorded_food_interval(tmp_path, interval):
    item = _write(tmp_path, _seed_meal(), food_interval=interval)
    with pytest.raises(ValueError, match="food_interval"):
        RecordedForaging(item, 0)


def test_calls_reach_the_next_observation_in_range_and_clear_on_silence(tmp_path):
    # In seed 31001 the second agent can back up until its partner comes into hearing range.
    commands = np.zeros((8, 2, 13), dtype=np.float32)
    commands[:7, 1, 1] = -1
    commands[:7, :, 6] = [1, -0.5]
    item = _write(tmp_path, commands, commands, signal_channels=1, food_interval=5)
    assert item["seeds"] == 2 and item["stage"] == "stage2"
    sim = RecordedForaging(item, 1)
    sim.reset_state()
    silent = _snapshot(sim)["foraging"]["calls"]
    assert all(values == [0, 0] for values in silent.values())
    for _ in range(6):
        sim.step_once()
        calls = _snapshot(sim)["foraging"]["calls"]
        assert calls["sent"] == [1, -0.5]
        assert calls["heard"] == calls["forward"] == calls["right"] == [0, 0]
    sim.step_once()
    calls = _snapshot(sim)["foraging"]["calls"]
    assert calls["heard"] == pytest.approx([-0.1693, 0.3291], abs=0.0001)
    assert calls["forward"] == pytest.approx([0.999, -0.999], abs=0.0001)
    assert calls["right"] == pytest.approx([0.0454, -0.0454], abs=0.0001)
    sim.step_once()
    assert _snapshot(sim)["foraging"]["calls"] == silent
    sim.reset_state()
    assert _snapshot(sim)["foraging"]["calls"] == silent


def test_last_call_is_sent_before_death_but_cannot_reach_the_next_decision(tmp_path):
    commands = np.zeros((9, 2, 13), dtype=np.float32)
    commands[:7, 1, 1] = -1
    commands[:, :, 6] = [1, -0.5]
    commands[7, 1, 6] = 0.5
    sim = RecordedForaging(_write(tmp_path, commands, commands, signal_channels=1), 1)
    # Give slot one enough energy to enter hearing range, then run out on the next action.
    sim.initial.bodies.energy[1] = 4.7
    sim.initial.bodies.health[1] = 1
    sim.reset_state()
    for _ in range(7):
        sim.step_once()
    assert _snapshot(sim)["foraging"]["calls"]["heard"][0] < 0
    for sent in ([1, 0.5], [1, 0]):
        sim.step_once()
        frame = _snapshot(sim)
        assert frame["agents"]["alive"] == [True, False]
        calls = frame["foraging"]["calls"]
        assert calls["sent"] == sent
        assert calls["heard"] == calls["forward"] == calls["right"] == [0, 0]


def test_legacy_signals_remain_ambient(tmp_path):
    commands = _seed_meal()
    snapshots = []
    for settings in ({}, {"signal_channels": 0}):
        sim = RecordedForaging(_write(tmp_path, commands, **settings), 0)
        sim.reset_state()
        sim.step_once()
        snapshots.append(_snapshot(sim))
    assert snapshots[0] == snapshots[1]
    assert "calls" not in snapshots[0]["foraging"]


@pytest.mark.parametrize("channels", [-1, 2, 1.0, True, [1], "1"])
def test_invalid_recorded_signal_channels(tmp_path, channels):
    item = _write(tmp_path, _seed_meal(), signal_channels=channels)
    with pytest.raises(ValueError, match="signal_channels"):
        RecordedForaging(item, 0)


def test_only_new_stage1_recordings_use_the_plant_cost(tmp_path):
    commands = _seed_meal()
    old = RecordedForaging(_write(tmp_path, commands), 0)
    new = RecordedForaging(_write(tmp_path, commands, plant_energy=-1), 0)
    old.reset_state()
    new.reset_state()
    assert "food_values" not in _snapshot(old)["foraging"]
    plant = old._chem.names.index("plant")
    assert old.foraging.active(old._state.step).energy[plant] == 20
    for _ in commands:
        assert _snapshot(new)["foraging"]["food_values"] == {"seed": 40, "plant": -1, "fruit": 60}
        new.step_once()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, [-1], "-1"])
def test_invalid_recorded_plant_energy(tmp_path, value):
    item = _write(tmp_path, _seed_meal(), plant_energy=value)
    with pytest.raises(ValueError, match="plant_energy"):
        RecordedForaging(item, 0)


def test_fractional_commands_and_extra_food_use_recorded_layout(tmp_path):
    commands = np.zeros((2, 2, 13), dtype=np.float32)
    commands[0, 1, 3:7] = [0.625, -0.75, 0.125, -0.375]
    commands[0, 1, 7:9] = [0.25, 0.5]
    standard = RecordedForaging(_write(tmp_path, commands, commands, commands), 2)
    standard.reset_state()
    item = _write(tmp_path, commands, commands, commands, extra_food_density=0.05)
    assert item["seeds"] == 3
    sim = RecordedForaging(item, 2)
    sim.reset_state()
    # Extra food on seed 31002 moves a spawn site. Build the terrain before choosing either start.
    assert _snapshot(sim)["foraging"]["cells"] == _snapshot(standard)["foraging"]["cells"] + 45
    assert sim.initial.bodies.pos[1].tolist() == [30, 10, 28]
    assert standard.initial.bodies.pos[1].tolist() == [30, 10, 27]
    np.testing.assert_array_equal(sim._actions.motion[0, 1], commands[0, 1, :6])
    assert sim._actions.signal[0, 1].item() == -0.375 and sim._actions.interaction[0, 1].item() == 1
    sim.step_once()
    delta = sim._state.bodies.energy - sim.initial.bodies.energy
    assert _snapshot(sim)["foraging"]["energy_delta"] == delta.tolist()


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
        np.zeros((1, 2, 13), dtype=np.float64),
        np.full((1, 2, 13), np.nan, dtype=np.float32),
        np.full((1, 2, 13), np.inf, dtype=np.float32),
        np.full((1, 2, 13), -1.01, dtype=np.float32),
        np.full((1, 2, 13), 2, dtype=np.int8),
        np.array([object()], dtype=object),
    ],
)
def test_malformed_commands_fail_before_playback(tmp_path, bad):
    item = _write(tmp_path, bad)
    with pytest.raises(ValueError):
        RecordedForaging(item, 0)


@pytest.mark.parametrize("density", [-0.1, np.nan, np.inf, [0.05], True, "0.05"])
def test_invalid_recorded_food_density(tmp_path, density):
    commands = np.zeros((1, 2, 13), dtype=np.float32)
    item = _write(tmp_path, commands, extra_food_density=density)
    with pytest.raises(ValueError, match="extra_food_density"):
        RecordedForaging(item, 0)


def test_discovery_skips_missing_seeds_and_links(tmp_path):
    path = tmp_path / runs.RECORDING
    commands = np.zeros((2, 2, 13), dtype=np.int8)
    np.savez(path, extra_food_density=0.05)
    assert str(tmp_path) not in runs.discover([tmp_path])
    np.savez(path, unknown=7, **{str(HOLDOUT_SEED_BASE): commands})
    assert str(tmp_path) not in runs.discover([tmp_path])
    np.savez(path, **{str(HOLDOUT_SEED_BASE + 1): commands})
    assert str(tmp_path) not in runs.discover([tmp_path])
    _write(tmp_path, commands)
    saved = path.rename(tmp_path / "other.npz")
    path.symlink_to(saved)
    assert str(tmp_path) not in runs.discover([tmp_path])


@pytest.mark.parametrize(
    ("seeds", "keys"),
    [
        (None, np.zeros((2, 2), np.int32)),
        (np.arange(2), None),
        (np.arange(2, dtype=np.int32), np.zeros((2, 2), np.int32)),
        (np.arange(2), np.zeros((2, 2), np.int64)),
        (np.arange(2), np.zeros((2, 2), np.uint32)),
        (np.arange(2)[:, None], np.zeros((2, 2), np.int32)),
        (np.arange(1), np.zeros((1, 2), np.int32)),
        (np.arange(2), np.zeros((1, 2), np.int32)),
        (np.arange(2), np.zeros((2, 3), np.int32)),
        (np.arange(2), np.zeros(4, np.int32)),
        (np.array([1, 1]), np.zeros((2, 2), np.int32)),
        (np.array([1, 2]), np.zeros((2, 2), np.int32)),
    ],
)
def test_invalid_seed_or_key_index_is_rejected_on_discovery_and_on_load(tmp_path, seeds, keys):
    actions = _seed_meal()
    item = _write(tmp_path, actions, actions)
    arrays = {"0": actions, "1": actions}
    if seeds is not None:
        arrays["world_seeds"] = seeds
    if keys is not None:
        arrays["world_keys"] = keys
    np.savez(tmp_path / runs.RECORDING, **arrays)
    assert str(tmp_path) not in runs.discover([tmp_path])
    with pytest.raises(ValueError):
        RecordedForaging(item, 0)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_seed_outside_viewer_range_is_rejected_even_with_a_matching_action_key(tmp_path, seed):
    fields = {"world_seeds": np.array([seed], np.int64), "world_keys": np.zeros((1, 2), np.int32)}
    np.savez(tmp_path / runs.RECORDING, **fields, **{str(seed): _seed_meal()})
    assert str(tmp_path) not in runs.discover([tmp_path])


def test_explicit_index_overrides_archive_entry_order_and_preserves_seed_limits(tmp_path):
    seeds = [2**32 - 1, 0]
    keys = np.array([[-(2**31), 2**31 - 1], [0, -9]], np.int32)
    commands = _seed_meal()
    actions = {"0": commands, str(seeds[0]): commands[:1]}
    np.savez(tmp_path / runs.RECORDING, **actions, world_seeds=np.asarray(seeds, np.int64), world_keys=keys)
    item = runs.discover([tmp_path])[str(tmp_path)]
    assert item["world_seeds"] == seeds and "world_keys" not in item
    for index, length in enumerate((1, 3)):
        sim = RecordedForaging(item, index)
        assert sim.info()["seed"] == seeds[index]
        assert sim.limit == length
