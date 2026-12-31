"""Verify separate weather and light clocks and the absorbed heat on an ordinary seasonal replay."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, seasonal, seasonal_evaluation
from evolutionary_neural_networks.scenarios.foraging.weather import HEAT_MODELS, Climate, Weather
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _trial(*options):
    args = seasonal.parse_args(["--start", "agent", "--out", "result", *options])
    return seasonal._trial(args)


def test_annual_daylight_default_and_separate_native_clock_for_every_layout():
    old = _trial("--summer-steps", "80")
    assert old.climate.high is None and old.climate.solar_peak == 0
    assert old.ecosystem().season_steps == old.climate.year_steps == 400
    assert _trial("--daylight-period", "0").ecosystem().config.season_ticks == 0
    hot = _trial(*"--high 30 --solar-peak 0.75 --period 320 --years 3 --daylight-period 960".split())
    assert hot.climate.low == 20 and hot.climate.year_steps == 320
    orchard = replace(hot, habitat="ecosystem")
    for trial in (hot, replace(orchard, footholds=2), replace(orchard, map_mix=(1, 1, 1, 1))):
        game = trial.ecosystem()
        assert game.steps == 960 and game.season_steps == 960
        assert game.config.season_ticks == 960 * game.config.physics_ticks


@pytest.mark.parametrize(
    "options",
    [
        "--low 22",
        "--low 22 --high 21",
        "--high nan",
        "--high inf",
        "--high 1e80",
        "--low nan --high 30",
        "--solar-peak nan",
        "--solar-peak -1",
        "--solar-peak inf",
        "--solar-peak 1e80",
        "--solar-peak 1 --heat-model legacy",
        "--daylight-period -1",
        "--daylight-period 2147483648",
    ],
)
def test_invalid_climate_is_rejected_before_run(options):
    with pytest.raises(SystemExit):
        _trial(*options.split())


@pytest.mark.parametrize("model", [m for m in HEAT_MODELS if m != "legacy"])
def test_warm_days_follow_each_world_clock_without_changing_the_sensed_frame(model):
    cfg = Climate(16, low=23, high=31, solar_peak=0.75, daylight_period=48, heat_model=model)
    trial = climate.Trial(cfg)
    state, seeds, chem, _ = next(trial.ecosystem().worlds(checkpoint.initialize(12), world_sequence(45130, 4)))
    weather = Weather.prepare(cfg, state.cells, chem, seeds)
    frames = state.replace(step=state.step.new_tensor([0, 5, 8, 16]))
    sensed, heat = weather.apply(frames)
    assert sensed is frames
    assert heat.outdoor.tolist() == [23, 27, 31, 23]
    assert heat.solar.tolist() == [0, 0.375, 0.75, 0]
    assert heat.solar_gain.shape == state.bodies.energy.shape
    _, unlit = replace(weather, climate=replace(cfg, solar_peak=0)).apply(frames)
    assert unlit.solar is unlit.solar_gain is None and torch.equal(unlit.outdoor, heat.outdoor)


def _check_budget(data, trial):
    heat, solar, track = data["heat"], data["solar"], data["track"]
    assert heat.shape[-1] == len(HEAT_FIELDS) == 7
    assert solar.shape == (*track.shape[:-1], 2)
    full, absorbed = solar[..., 0], solar[..., 1]
    assert np.all((absorbed >= 0) & (absorbed <= full))
    assert np.any((absorbed > 0) & (absorbed < full))
    np.testing.assert_array_equal(full[:, ::16], 0)
    np.testing.assert_array_equal(full[:, 8::16], trial.climate.solar_peak)
    temp = track[..., climate.FIELDS.index("temp")]
    previous = np.roll(temp, 1, axis=1)
    previous[:, 0] = trial.ecosystem().config.body.initial_temp
    expected = previous + heat[..., HEAT_FIELDS.index("generated")] + absorbed - heat[..., HEAT_FIELDS.index("loss")]
    np.testing.assert_array_equal(temp, expected)
    np.testing.assert_array_equal(track[..., 14], (track[..., 9] - track[..., 3]) * track[..., 5])


def test_replay_checks_solar_rows_and_displays_only_the_last_completed_step(tmp_path):
    path = tmp_path / "g0007"
    trial = climate.Trial(Climate(16, low=20, high=30, solar_peak=0.75, daylight_period=48), years=3)
    metrics = seasonal_evaluation.record(path, checkpoint.initialize(28), 7, trial, 45130, 2)
    assert len(metrics["heatwaves"]) == 3 and "winters" not in metrics
    archive = path / "seasonal/live.npz"
    with np.load(archive) as saved:
        data = dict(saved)
    _check_budget(data, trial)
    assert metrics["solar_gain_degrees"] == data["solar"][..., 1].sum(axis=1).mean()
    item = joint_catalog.describe(path)
    assert item["season_steps"] == 48 and item["options"]["trial"].climate == trial.climate
    replay = joint.load(item, 1)
    replay.reset_state()
    assert "heat" not in json.loads(replay.state(-1)[1])["foraging"]
    for step in range(replay.limit):
        replay.step_once()
        heat = json.loads(replay.state(-1)[1])["foraging"]["heat"]
        assert heat["solar"] == data["solar"][1, step].tolist()
    replay.reset_state()
    assert "heat" not in json.loads(replay.state(-1)[1])["foraging"]
    data["solar"][1, 8, 0, 1] /= 2
    np.savez(archive, **data)
    changed = joint.load(item, 1)
    changed.reset_state()
    for _ in range(8):
        changed.step_once()
    with pytest.raises(ValueError, match="solar heat differs at step 9"):
        changed.step_once()
    data["solar"][1, 8, 0, 1] = np.nan
    np.savez(archive, **data)
    with pytest.raises(ValueError, match="finite float32 validation solar"):
        joint.load(item, 1)
    np.savez(archive, **{**data, "solar": data["solar"][..., :1]})
    assert joint_catalog.describe(path)["preview_type"] == "unavailable"
