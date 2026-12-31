"""Check seasonal heat against actual terrain edits, energy feedback and replayed decisions."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, seasonal, seasonal_evaluation, steering
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.world import resolve_step
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS
from evolutionary_neural_networks.viewer import joint, joint_catalog


def _winter(**settings):
    trial = climate.Trial(Climate(80, low=-16, **settings))
    state, seeds, chem, cfg = next(trial.ecosystem().worlds(checkpoint.initialize(27), world_sequence(1, 1)))
    state.cells.material[:, 1:-1, 1:-1, 1:-1] = chem.names.index("air")
    state.cells.temp.fill_(-16)
    state.cells.material[:, 1:-1, 1:3, 1:-1] = chem.names.index("rock")
    state.bodies.pos[0] = torch.tensor([[10, 3, 10], [11, 3, 10]])
    state.bodies.facing.fill_(2)
    state = state.replace(step=state.step + 40)
    return state, Weather.prepare(trial.climate, state.cells, chem, seeds), chem, replace(cfg, physics_ticks=0)


def _act(state, weather, chem, cfg, verb=0):
    cmd = torch.zeros(1, 2, 13)
    cmd[0, 0, 7 + verb] = 1
    exposed, heat = weather.apply(state)
    assert exposed is state
    after, _, resolved = resolve_step(state, cmd, None, chem, cfg, heat=heat, record_events=True)
    return (
        adaptation.energy_feedback(state.bodies, after),
        dict(zip(HEAT_FIELDS, heat.readings.unbind(-1), strict=True)),
        resolved,
    )


@pytest.mark.parametrize(
    ("model", "factor"), [("exchange-v4", 0.5), ("exchange-v3", 0.5), ("exchange-v2", 0.5), ("exchange-v1", 1.0)]
)
def test_actual_pickup_and_placement_change_wind_on_the_same_step(model, factor):
    state, weather, chem, cfg = _winter(heat_model=model)
    state.cells.material[0, 9, 3, 10] = chem.names.index("clay")
    carrying, before, _ = _act(state, weather, chem, cfg, 2)
    assert carrying.bodies.inv_has[0, 0, 0]
    assert before["lee"][0, 0] == factor and before["end_lee"][0, 0] == 0
    assert before["wind_speed"].eq(9).all()
    _, unbuilt, _ = _act(carrying, weather, chem, cfg)
    built, after, resolved = _act(carrying, weather, chem, cfg, 3)
    assert resolved[-1][1][0, 0]
    torch.testing.assert_close(after["end_lee"], factor * torch.tensor([[1.0, 6 / 7]]))
    assert after["wind_speed"][0, 0] == 9 * (1 - factor) < after["wind_speed"][0, 1]
    assert torch.equal(after["local_temp"], unbuilt["local_temp"])
    assert (after["loss"] < unbuilt["loss"]).all()
    assert after["loss"][0, 0] < after["loss"][0, 1]
    assert torch.equal(built.last_reward_delta, built.bodies.energy - carrying.bodies.energy)
    _, reversed_wind, _ = _act(built.replace(step=built.step + 80), weather, chem, cfg)
    assert reversed_wind["wind_speed"].eq(9).all()


@pytest.mark.parametrize(
    ("model", "local"), [("exchange-v4", -12), ("exchange-v3", -12), ("exchange-v2", 0), ("exchange-v1", 0)]
)
def test_draft_under_one_roof_renews_outdoor_air_and_preserves_replays(model, local):
    state, weather, chem, cfg = _winter(heat_model=model)
    state.cells.material[0, 10, 4, 10] = chem.names.index("wood")
    state.cells.temp.zero_()
    _, heat, _ = _act(state, weather, chem, cfg)
    assert heat["wind_speed"].eq(9).all()
    assert heat["local_temp"].tolist() == [[local, -12]]


def test_earlier_adapter_cannot_read_a_version_as_the_old_wind_flag(monkeypatch):
    from evolutionary_neural_networks.sim_adapter import _buffers

    state, weather, chem, cfg = _winter()
    original = _buffers.function

    def older(name, *args):
        if name == "bruh_airflow_version":
            raise AttributeError(name)
        return original(name, *args)

    monkeypatch.setattr(_buffers, "function", older)
    _buffers._require_seasons.cache_clear()
    with pytest.raises(RuntimeError, match="matching Sim adapter"):
        _act(state, weather, chem, cfg)


@pytest.mark.parametrize("continuous", [False, True])
def test_warming_spends_reserves_once_and_makes_a_signed_heat_deposit(continuous):
    state, weather, chem, cfg = _winter(heat_model="exchange-v3", heat_per_energy=0.75, max_shiver=0.5, insulation=0.4)
    if continuous:
        state = state.replace(bodies=state.bodies.continuous())
    state.bodies.body_temp.fill_(8)
    state.bodies.energy[0] = torch.tensor([12.0, 0.375])
    after, heat, (cells, bodies, cost, _) = _act(state, weather, chem, cfg)
    assert cost.eq(0.25).all() and torch.equal(bodies.energy, state.bodies.energy - cost)
    assert torch.equal(heat["shiver_cost"], torch.tensor([[0.5, 0.125]]))
    assert torch.equal(after.last_reward_delta, -(cost + heat["shiver_cost"]))
    assert torch.equal(heat["generated"], -0.75 * after.last_reward_delta)
    assert torch.equal(after.bodies.body_temp, state.bodies.body_temp + heat["generated"] - heat["loss"])
    assert cells.temp[0, 10, 3, 10] == -16 < after.cells.temp[0, 10, 3, 10]
    assert after.bodies.health.eq(cfg.body.max_health).tolist() == [[True, False]]
    assert state.cells.temp.eq(-16).all()


def test_exchange_buffers_require_compatible_shapes_and_writable_output():
    state, weather, chem, cfg = _winter()
    _, heat = weather.apply(state)
    bad = [
        replace(heat, direction=heat.direction.long()),
        replace(heat, outdoor=heat.outdoor[0]),
        replace(heat, readings=heat.readings[..., :-1].contiguous()),
        replace(heat, readings=torch.zeros(1, 7, 2).transpose(1, 2)),
        replace(heat, reach=2**32 + 1),
        replace(heat, airflow=True),
        replace(heat, loss_response=1),
    ]
    for request in bad:
        with pytest.raises(ValueError):
            resolve_step(state, torch.zeros(1, 2, 13), None, chem, cfg, heat=request)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--wind-speed", "-1"),
        ("--max-shiver", "inf"),
        ("--insulation", "1.1"),
        ("--heat-per-energy", "nan"),
        ("--wind-speed", "1e100"),
    ],
)
def test_invalid_thermal_settings_fail_before_training(option, value):
    with pytest.raises(SystemExit):
        seasonal.parse_args(["--start", "agent", "--out", "run", option, value])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
@pytest.mark.parametrize("model", ["exchange-v1", "exchange-v2", "exchange-v3", "exchange-v4"])
def test_continuous_replay_checks_the_whole_budget_and_resets_the_panel(tmp_path, device, model):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    weather = Climate(16, low=-23, wind_speed=7, insulation=0.6, max_shiver=0.5, heat_model=model)
    trial = climate.Trial(weather, years=2)
    path = tmp_path / "winner"
    with torch.no_grad(), torch.device(device):
        agent = replace(checkpoint.initialize(28), steering=torch.zeros(steering.WIDTH))
        seasonal_evaluation.record(path, agent, 7, trial, 1010, 2)
    item = joint_catalog.describe(path)
    assert item["options"]["trial"].climate == trial.climate
    replay = joint.load(item, 1)
    replay.reset_state()
    file = path / "seasonal/live.npz"
    with np.load(file) as saved:
        data = dict(saved)
    for tick in range(replay.limit):
        replay.step_once()
        heat = json.loads(replay.state(-1)[1])["foraging"]["heat"]
        assert heat["wind_speed"] == 7 and heat["insulation"] == 0.6
        assert heat["bodies"][0] == dict(zip(HEAT_FIELDS, data["heat"][1, tick, 0], strict=True))
        if tick == 8:
            assert heat["outdoor"] == -23
    replay.reset_state()
    assert "heat" not in json.loads(replay.state(-1)[1])["foraging"]
    data["heat"][1, 0, 0, -1] += 1
    np.savez(file, **data)
    with pytest.raises(ValueError, match="heat budget differs at step 1"):
        joint.load(item, 1)
    np.savez(file, **{**data, "heat": data["heat"][..., 1:]})
    assert joint_catalog.describe(path)["preview_type"] == "unavailable"


def test_command_options_reach_sim():
    options = "--low -9 --reach 5 --wind-speed 7 --insulation 0.4 --heat-per-energy 2 --max-shiver 0.5"
    args = seasonal.parse_args(["--start", "agent", "--out", "run", *options.split()])
    trial = seasonal._trial(args)
    state, seeds, chem, _ = next(trial.ecosystem().worlds(checkpoint.initialize(27), world_sequence(1, 1)))
    winter = state.replace(step=state.step + trial.climate.period // 2)
    _, heat = Weather.prepare(trial.climate, state.cells, chem, seeds).apply(winter)
    assert heat.outdoor.eq(-9).all()
    settings = (heat.reach, heat.wind_speed, heat.insulation, heat.heat_per_energy, heat.max_shiver)
    assert settings == (5, 7, 0.4, 2, 0.5)
    legacy = seasonal.parse_args(["--start", "agent", "--out", "run", "--heat-model", "legacy"])
    assert seasonal._trial(legacy).climate.heat_model == "legacy"
    assert seasonal.parse_args(["--start", "agent", "--out", "run"]).heat_model == "exchange-v5"


def test_summary_and_track_use_the_matching_heat_columns():
    trial = climate.Trial(Climate(16, low=-16), years=1, habitat="forest")
    data = climate.collect(checkpoint.initialize(27), trial, 1010, 4, record=True)
    track = dict(zip(climate.FIELDS, np.moveaxis(data["track"], -1, 0), strict=True))
    heat = dict(zip(HEAT_FIELDS, np.moveaxis(data["heat"], -1, 0), strict=True))
    assert not np.array_equal(heat["lee"], heat["end_lee"])
    np.testing.assert_array_equal(track["lee"], heat["lee"])
    np.testing.assert_array_equal(track["end_lee"], heat["end_lee"])
    summary = seasonal_evaluation._metrics(data, trial.ecosystem().config.body, 0)
    names = {"shiver_energy": "shiver_cost", "generated_degrees": "generated", "net_heat_loss_degrees": "loss"}
    for total, field in names.items():
        assert summary[total] == pytest.approx(heat[field].sum(1).mean())


def test_viewer_names_the_wind_and_hides_the_heat_of_dead_agents(tmp_path):
    trial = climate.Trial(Climate(16), years=1)
    path = tmp_path / "winner"
    with torch.no_grad():
        seasonal_evaluation.record(path, checkpoint.initialize(28), 7, trial, 1010, 4)
    item = joint_catalog.describe(path)
    winds = set()
    for index in range(4):
        replay = joint.load(item, index)
        replay.step_once()
        heat = json.loads(replay.state(-1)[1])["foraging"]["heat"]
        assert heat["direction"] == ("+x", "-x", "+z", "-z")[replay.weather.wind.item()]
        winds.add(heat["direction"])
    assert len(winds) > 1
    replay.step_once()
    replay._frames[1, 0, climate.FIELDS.index("alive")] = 0
    bodies = replay._encode_snapshot(replay._state)["foraging"]["heat"]["bodies"]
    assert bodies[0] is None and bodies[1] is not None
