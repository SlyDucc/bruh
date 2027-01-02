"""Check weather, wind controls and feedback across native foraging lives."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, context, search
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather, _temperature, season, wind_shadows
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel


def test_wind_directions_are_finite_and_never_wrap():
    rock = torch.zeros((2, 8, 10), dtype=torch.bool)
    rock[0, 2, 3] = True
    rock[0, 7, 8] = True
    shadow = wind_shadows(rock, 4)
    assert shadow.shape == (2, 4, 8, 10)
    assert not shadow[1].any()
    assert not shadow[0, 0, 0, 8]
    assert not shadow[0, 3, 2, -1]
    assert shadow[0, 0, 2:, 3].tolist() == [0, 1, 0.75, 0.5, 0.25, 0]
    assert shadow[0, 1, :3, 3].tolist() == [0.75, 1, 0]
    assert shadow[0, 2, 2, 4] == shadow[0, 3, 2, 2] == 1


def test_winter_uses_the_world_clock_and_changes_wind_in_a_new_year():
    climate = Climate(80, heat_model="legacy")
    years, cold = season(torch.tensor([0, 20, 25, 30, 50, 55, 60, 105]), climate)
    assert years.tolist() == [0] * 7 + [1]
    assert cold.tolist() == [0, 0, 0.5, 1, 1, 0.5, 0, 0.5]
    shelter = torch.tensor([[[[0.0, 1.0]], [[1.0, 0.0]]]])
    weather = Weather(climate, shelter, ())
    early, _ = weather.field(torch.tensor([40]))
    late, _ = weather.field(torch.tensor([120]))
    assert early.tolist() == [[[-3, 14.25]]]
    assert early.equal(late.flip(2))
    assert weather.field(torch.tensor([80]))[0].eq(20).all()


@pytest.mark.parametrize(
    "values",
    [
        dict(period=0),
        dict(period=1, low=float("nan")),
        dict(period=1, reach=0),
        dict(period=8, wind_turn_steps=True),
        dict(period=8, wind_turn_steps=1.5),
        dict(period=8, heat_model="legacy", dynamic_shelter=False, wind_turn_steps=2),
    ],
)
def test_invalid_weather_is_rejected(values):
    with pytest.raises(ValueError):
        Climate(**values)


def test_turning_wind_follows_each_maps_clock_across_years_and_repeated_candidates():
    clock = Climate(16, offset=5, wind_turn_steps=3)
    trial = climate.Trial(clock)
    state, _, chem, _ = next(trial.ecosystem().worlds(checkpoint.initialize(11), world_sequence(7, 3)))
    weather = Weather.prepare(clock, state.cells, chem, [7, 8, 7])
    reverse = Weather.prepare(replace(clock, reverse=True), state.cells, chem, [7, 8, 7])
    alone = Weather.prepare(replace(clock, offset=0), state.cells, chem, [7, 8, 7])
    rows = []
    for tick in range(24):
        now = state.replace(step=state.step + tick)
        _, heat = weather.apply(now)
        _, other = reverse.apply(now)
        _, shifted = alone.apply(now.replace(step=now.step + clock.offset))
        assert torch.equal(heat.direction ^ 1, other.direction)
        assert torch.equal(heat.direction, shifted.direction)
        assert torch.equal(heat.outdoor, shifted.outdoor)
        rows.append(heat.direction)
    headings = torch.stack(rows)
    assert torch.equal(headings[:, 0], headings[:, 2])
    assert torch.equal(headings[:12], headings[12:])
    assert torch.equal(headings[6:], headings[:-6] ^ 1)
    assert torch.all((headings[3:] >> 1) != (headings[:-3] >> 1))
    assert torch.all(headings[:12].sort(0).values == torch.arange(4).repeat_interleave(3)[:, None])


def test_opposing_weather_preserves_the_actual_ridges_and_other_materials():
    trial = climate.Trial(Climate(80, heat_model="legacy"))
    agent = checkpoint.initialize(71)
    state, seeds, chem, _ = next(trial.ecosystem().worlds(agent, world_sequence(3300, 2)))
    baseline = state.cells.temp.clone()
    live = Weather.prepare(trial.climate, state.cells, chem, seeds)
    other = Weather.prepare(replace(trial.climate, reverse=True), state.cells, chem, seeds)
    assert torch.equal(live.protection, other.protection.flip(1))
    assert not torch.equal(live.protection, other.protection)
    winter = state.replace(step=state.step + 40)
    after, _ = live.apply(winter)
    expected = torch.isin(state.cells.material, torch.tensor(live.affected))
    assert torch.equal(after.cells.temp != baseline, expected)
    assert after.cells.material.equal(state.cells.material)
    assert state.cells.temp.equal(baseline)
    assert state.bodies is after.bodies


@pytest.mark.slow
def test_fused_weather_rechecks_material_and_preserves_temperature_rounding():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    material = (torch.arange(2 * 17 * 16 * 19, device="cuda") % 24).byte().view(2, 17, 16, 19)
    temp = torch.full_like(material, 18.25, dtype=torch.bfloat16)
    field = torch.linspace(-3.0, 20.0, 2 * 17 * 19, device="cuda").view(2, 17, 19)
    kinds = (0, 12, 13, 14)
    update = cuda_kernel(_temperature)
    for cells in (material, material.roll(1, -1)):
        expected = _temperature(cells, temp, field, kinds)
        actual = update(cells, temp, field, kinds)
        assert torch.equal(actual, expected)
        assert actual.dtype == temp.dtype


def test_candidate_batching_replays_native_full_lives_and_energy_changes():
    agent = replace(
        checkpoint.initialize(27),
        lifetime_rate=0.8,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        responses=torch.zeros(context.LOCAL_WIDTH),
    )
    trial = climate.Trial(Climate(16, heat_model="legacy"), years=1)
    ordinary = climate.collect(agent, trial, 42, 2)
    weights = search.parameters(agent)
    pair = np.stack((weights, weights))
    repeated = climate.collect(agent, trial, 42, 2, variants=pair, detail=False)
    np.testing.assert_array_equal(repeated["seeds"], [42, 42, 43, 43])
    np.testing.assert_array_equal(repeated["track"], ordinary["track"].repeat(2, 0))
    fields = dict(zip(climate.FIELDS, np.moveaxis(ordinary["track"], -1, 0), strict=True))
    np.testing.assert_array_equal(fields["reward"], (fields["after_energy"] - fields["energy"]) * fields["alive"])
    np.testing.assert_array_equal(fields["after_health"][:, :-1], fields["health"][:, 1:])
    assert np.any(fields["temp"] < 15)


@pytest.mark.parametrize(("period", "step", "lee"), [(320, 233, 6 / 7), (480, 345, 1)])
def test_air_temperature_matches_cuda_clock_at_rounding_boundary(period, step, lee):
    shadow = torch.full((1, 2, 1, 1), lee, dtype=torch.float32)
    tick = torch.tensor([step])
    current = Climate(period, dynamic_shelter=False, heat_model="legacy")
    legacy = replace(current, reciprocal_phase=False)
    assert Weather(current, shadow, ()).field(tick)[0].bfloat16().item() == 18.625
    assert Weather(legacy, shadow, ()).field(tick)[0].bfloat16().item() == 18.5


@pytest.mark.slow
def test_all_phases_match_between_training_and_cpu_playback():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    for period in (320, 480, 800):
        clock = Climate(period, dynamic_shelter=False, heat_model="legacy")
        ticks = torch.arange(2 * period)
        protection = torch.linspace(0, 1, 8).expand(2 * period, 2, 1, 8)
        cpu = Weather(clock, protection, ()).field(ticks)[0]
        gpu = Weather(clock, protection.cuda(), ()).field(ticks.cuda())[0]
        assert torch.equal(cpu, gpu.cpu())
