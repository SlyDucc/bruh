"""Check relative wind sensing, the longer summer calendar and unmodified inheritance from an older policy."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, credit, seasonal, wind
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, season, winter_windows
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS, POSE_WIDTH, HeatExchange


def test_local_wind_rotates_with_the_body_and_vanishes_in_still_air():
    speed = torch.tensor([[9.0, 4.5, 0, 2.25]]).expand(4, -1)
    report = torch.zeros(4, 4, len(HEAT_FIELDS))
    report[..., wind.SPEED] = speed
    heat = HeatExchange(torch.zeros(4), torch.arange(4), report)
    body = SimpleNamespace(facing=torch.arange(4).expand(4, -1), pose=None)
    seen = wind.observe(body, heat)
    assert torch.equal(seen[..., 2], speed)
    assert seen[:, 0, :2].tolist() == [[9, 0], [-9, 0], [0, 9], [0, -9]]
    assert seen[0, :, 1].tolist() == [0, -4.5, 0, 2.25]
    assert seen[:, 2].eq(0).all()
    body.pose = torch.zeros(4, 4, POSE_WIDTH)
    body.pose[..., 6] = 0.25
    body.pose[..., 8] = -0.5
    along, right, local = wind.observe(body, heat).unbind(-1)
    torch.testing.assert_close(torch.hypot(along, right), local)
    assert float(along[0, 0]) == pytest.approx(9 * np.cos(np.pi / 8))
    assert float(right[0, 0]) == pytest.approx(-9 * np.sin(np.pi / 8))


def test_neutral_columns_preserve_action_and_brain_then_allow_per_body_changes():
    query = torch.tensor([[[9.0, 0, 9], [0.0, -4.5, 4.5]]])
    params = {"input_bias": torch.ones(1, 2, 8)}
    credit_values = torch.randn(2, credit.MOTORS), torch.randn(2, credit.TOOLS)
    rows = torch.zeros(2, wind.width(8))
    adjusted, (motion, tool) = wind.project(rows, query, params, credit_values)
    assert torch.equal(adjusted["input_bias"], params["input_bias"])
    assert torch.equal(motion, credit_values[0]) and torch.equal(tool, credit_values[1])
    rows[0, 0] = 1
    rows[1, 8 * 3 + 1] = 1
    rows[0, -1] = 2
    adjusted, (motion, tool) = wind.project(rows, query, params, None)
    assert adjusted["input_bias"][0, :, 0].tolist() == [2, 1] and params["input_bias"].eq(1).all()
    assert motion[:, 0].tolist() == [0, -0.5] and tool[:, -1].tolist() == [2, 0]


def test_transfer_to_wind_sensing_preserves_first_trajectory():
    old = checkpoint.initialize(35)
    new = replace(old, wind_weights=torch.zeros(wind.width(old.brain.config.projection_width)))
    trial = climate.Trial(Climate(8), years=1, habitat="wind_plain")
    previous = climate.collect(old, trial, 3, 2, record=True, detail=False)
    current = climate.collect(new, trial, 3, 2, record=True, detail=False)
    for key in previous:
        np.testing.assert_array_equal(previous[key], current[key])


def test_longer_summer_keeps_the_whole_winter_and_reverses_at_year_boundaries():
    climate = Climate(80, summer_steps=39)
    year, chill = season(torch.arange(238), climate)
    assert year.tolist() == [0] * 119 + [1] * 119
    original = season(torch.arange(80), Climate(80))[1]
    expected = torch.cat((torch.zeros(39), original)).repeat(2)
    assert torch.equal(chill, expected)
    windows = list(winter_windows(climate, 238))
    for number, peak, thaw in windows:
        assert thaw == number * 119 + 98
        np.testing.assert_array_equal(peak, ((chill == 1) & (year == number)).numpy())
    assert [t for _, _, t in winter_windows(climate, 200)] == [98, None]


def test_summer_extends_the_crop_calendar_and_the_daylight_clock():
    weather = Climate(80)
    trial = climate.Trial(weather, years=2, crop_range=(10, 50))
    chem = compile_catalog()
    original = trial.nutrition(chem, [8, 9])["plan"]
    long = replace(trial, climate=replace(weather, summer_steps=31))
    extra = long.nutrition(chem, [8, 9])
    assert long.ecosystem().steps == 222 and long.ecosystem().season_steps == 111
    assert extra["interval"] == 1
    expanded = original.repeat_interleave(torch.tensor([51, 20, 20, 20] * 2), dim=1)
    assert torch.equal(expanded, extra["plan"])


def test_plain_defaults_and_older_airflow_settings_remain_separate():
    args = ["--start", "in", "--out", "out"]
    new = seasonal.parse_args(args)
    assert new.habitat == "wind_plain" and new.heat_model == "exchange-v4"
    assert (new.low, new.period, new.reach, new.max_shiver) == (-30, 320, 3, 0.5)
    old = seasonal.parse_args([*args, "--heat-model", "exchange-v3"])
    assert (old.habitat, old.period, old.max_shiver) == ("valleys", 800, 0.25)
    with pytest.raises(SystemExit):
        seasonal.parse_args([*args, "--summer-steps", "-1"])
