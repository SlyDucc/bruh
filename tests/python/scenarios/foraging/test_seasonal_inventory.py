"""Check the native carry capacity in seasonal lives, mixed terrain and recorded foraging playback."""

from dataclasses import replace

import numpy as np
import pytest

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import (
    benchmark,
    checkpoint,
    climate,
    seasonal,
    seasonal_evaluation,
)
from evolutionary_neural_networks.viewer import joint, joint_catalog, runs
from evolutionary_neural_networks.viewer.replay import RecordedForaging


def test_single_slot_default_keeps_original_trajectories():
    agent = checkpoint.initialize(3)
    base = climate.Trial(climate.Climate(8), 1, 16, "ecosystem")
    assert base.inventory_size == 1
    expected = climate.collect(agent, base, 5, 2, record=True)
    explicit = climate.collect(agent, replace(base, inventory_size=1), 5, 2, record=True)
    for key, data in expected.items():
        np.testing.assert_array_equal(explicit[key], data)


@pytest.mark.parametrize("terrain", ["", "--footholds 0", "--map-mix 1 1 1 1 --tall-ledge-fraction 1"])
def test_capacity_reaches_each_body_and_replays_every_map(tmp_path, terrain):
    options = "--start a --out b --period 8 --years 1 --side 16 --inventory-size 2 --habitat ecosystem"
    trial = seasonal._trial(seasonal.parse_args((options + " " + terrain).split()))
    assert trial.ecosystem().config.body.inventory_size == 2
    root = tmp_path / "recorded"
    agent = replace(checkpoint.initialize(8), inventory_mask=True)
    seasonal_evaluation.record(root, agent, 1, trial, 8, 4)
    info = joint_catalog.describe(root)
    assert info["options"]["trial"].inventory_size == 2
    for i in range(4):
        replay = joint.load(info, i)
        assert replay.initial.bodies.inv_has.shape == (1, 2, 2)
        replay.reset_state()
        for _ in range(replay.limit):
            replay.step_once()
        assert replay.status()["step"] == 8


@pytest.mark.parametrize("size", [0, -1, True, 1.5, 2**30])
def test_reject_invalid_slot_counts_before_reset(size):
    with pytest.raises(ValueError, match="inventory_size"):
        climate.Trial(climate.Climate(8), inventory_size=size).ecosystem()


@pytest.mark.parametrize("slots", [1, 3])
def test_other_foraging_recordings_restore_the_body(tmp_path, slots):
    game = benchmark.Ecosystem(4, 2, 0.05, inventory_size=slots)
    root = tmp_path / "recorded"
    benchmark.evaluate(checkpoint.initialize(4), game, holdout_pairs(1), 0.08, root, recording=True)
    with np.load(root / runs.RECORDING) as tape:
        assert ("inventory_size" in tape) == (slots != 1)
    info = runs.discover([root])[str(root)]
    replay = RecordedForaging(info, 0)
    assert replay.initial.bodies.inv_has.shape == (2, slots)
    replay.reset_state()
    with np.load(root / "trace.npz") as trace:
        for energies in trace["frames"][0, ..., list(trace["fields"]).index("after_energy")]:
            replay.step_once()
            np.testing.assert_array_equal(replay._state.bodies.energy, energies)


@pytest.mark.parametrize("invalid", [False, 0, [1, 1], 1.2, 2**30])
def test_replay_rejects_invalid_inventory_size(tmp_path, invalid):
    root = tmp_path / "recorded"
    game = benchmark.Ecosystem(4, 2, 0.05)
    benchmark.evaluate(checkpoint.initialize(4), game, holdout_pairs(1), 0.08, root, recording=True)
    item = runs.discover([root])[str(root)]
    with np.load(root / runs.RECORDING) as tape:
        data = dict(tape)
    np.savez(root / runs.RECORDING, **data, inventory_size=invalid)
    with pytest.raises(ValueError, match="inventory_size"):
        RecordedForaging(item, 0)
