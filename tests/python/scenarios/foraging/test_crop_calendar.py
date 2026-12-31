"""Verify irregular food schedules, native food control and playback with inherited motor and spatial weights."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    crop_calendar,
    lineage,
    mobility,
    places,
    search,
    seasonal,
    seasonal_evaluation,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer import joint, joint_catalog


def test_irregular_food_calendar_has_unannounced_repeats_and_reversals_independent_of_weather_and_batch():
    chem = compile_catalog()
    trial = climate.Trial(climate.Climate(52), years=2, crop_range=(10, 90), crop_window=(7, 13))
    plan = trial.nutrition(chem, [11, 12, 11, 13])
    assert plan["interval"] == 1
    table = plan["plan"]
    assert torch.equal(table[0], table[2])
    shifted = replace(trial, climate=climate.Climate(40, summer_steps=12, reverse=True))
    assert torch.equal(shifted.nutrition(chem, [13, 12, 11])["plan"], table[[3, 1, 0]])
    fruit = chem.names.index("fruit")
    seed = chem.names.index("seed")
    aux = [i for i in range(len(chem.names)) if i not in (fruit, seed)]
    assert torch.equal(table[..., aux], chem.energy[aux].expand_as(table[..., aux]))
    assert (table[..., fruit] + table[..., seed]).eq(100).all()
    sizes = set()
    changes = set()
    for world, key in enumerate([11, 12, 11, 13]):
        prior = None
        for a, b, rich in crop_calendar.segments(key, trial.crop_window, 104):
            if b < 104:
                sizes.add(b - a)
            if prior is not None:
                changes.add(rich == prior)
            assert table[world, a:b, fruit].eq(90 if rich else 10).all()
            prior = rich
    assert sizes <= set(range(7, 14)) and len(sizes) > 1 and changes == {False, True}


@pytest.mark.parametrize(
    "flags",
    ["--crop-window 0 10", "--crop-window 9 7", "--native-food --crop-window 5 8", "--native-food --crops 10 90"],
)
def test_invalid_food_profiles_fail_before_training(flags):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "old", "--out", "new", *flags.split()])


def test_native_food_does_not_schedule_crop_changes():
    args = seasonal.parse_args("--start old --out new --native-food".split())
    trial = seasonal._trial(args)
    assert trial.crop_range is None and trial.nutrition(compile_catalog(), [17]) == {}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_transferred_agent_can_evolve_speed_and_place_recall_with_calendar_replay(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    start, path = tmp_path / "parent", tmp_path / "g0008"
    base = checkpoint.initialize(27)
    old = replace(base, lifetime_rate=0.8, voice=Voice(torch.zeros(WIDTH)), feedback=torch.zeros(search.BASE - WIDTH))
    checkpoint.save(start, old, 0)
    argv = "--mobility-gain --place-memory --credit-mode energy --period 16 --years 1 --crops 10 90 --crop-window 2 5"
    args = seasonal.parse_args(["--start", str(start), "--out", str(path), *argv.split()])
    trial = seasonal._trial(args)
    with torch.no_grad(), torch.device(device):
        agent = seasonal._founder(args)
        assert agent.place_weights.shape == (places.WIDTH,) and agent.place_weights.eq(0).all()
        assert agent.mobility_weights.shape == (mobility.WIDTH,) and agent.mobility_weights.eq(0).all()
        family = lineage.Family.sample(agent, 12, 3)
        child = family.member(1)
        assert child.place_weights.ne(0).any() and child.mobility_weights.ne(0).any()
        seasonal_evaluation.record(path, child, 8, trial, 312, 3)
    restored = checkpoint.initialize(0, path)
    assert torch.equal(restored.place_weights, child.place_weights.cpu())
    assert torch.equal(restored.mobility_weights, child.mobility_weights.cpu())
    item = joint_catalog.describe(path)
    assert item["preview_type"] == "recorded"
    replay = joint.load(item, 2)
    replay.reset_state()
    for _ in range(replay.limit):
        replay.step_once()
    with np.load(path / "seasonal/live.npz") as recorded:
        t = recorded["track"]
        np.testing.assert_array_equal(t[..., 14], (t[..., 9] - t[..., 3]) * t[..., 5])
