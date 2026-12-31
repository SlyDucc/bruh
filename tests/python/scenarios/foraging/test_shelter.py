"""Exercise shelter through the material grid, native inventory and the weather seen at body height."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate
from evolutionary_neural_networks.scenarios.foraging.weather import Climate, Weather, _live_shadow, wind_shadows
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.scenarios.world import resolve_step
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_each_level_uses_its_own_upwind_neighbors_without_wrapping(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rock = torch.rand(4, 10, 6, 14, generator=torch.Generator().manual_seed(137)) < 0.14
    rock[:, [0, -1]] = True
    rock[:, :, :, [0, -1]] = True
    inside = rock.clone()
    inside[:, [0, -1]] = False
    inside[:, :, :, [0, -1]] = False
    expected = torch.stack([wind_shadows(plane, 7) for plane in inside.unbind(2)], 3)
    wind = torch.arange(4, device=device)
    run = _live_shadow if device == "cpu" else cuda_kernel(_live_shadow)
    for shift in range(4):
        directions = (wind + shift) % 4
        values = run(rock.byte().to(device), torch.tensor([False, True], device=device), directions, 7)
        wanted = expected[torch.arange(4), directions.cpu()]
        torch.testing.assert_close(values.cpu()[:, 1:-1, :, 1:-1], wanted[:, 1:-1, :, 1:-1], rtol=0, atol=0)


def _winter():
    trial = climate.Trial(Climate(80, heat_model="legacy"))
    agent = checkpoint.initialize(27)
    state, seeds, chem, cfg = next(trial.ecosystem().worlds(agent, world_sequence(1, 1)))
    state.cells.material[:, 1:-1, 1:-1, 1:-1] = chem.names.index("air")
    state.cells.material[:, 1:-1, 1:3, 1:-1] = chem.names.index("rock")
    state.cells.material[0, 9, 3, 10] = chem.names.index("clay")
    state.bodies.pos[0] = torch.tensor([[10, 3, 10], [11, 3, 10]])
    state.bodies.facing.fill_(2)
    state = state.replace(step=state.step + 40)
    return state, Weather.prepare(trial.climate, state.cells, chem, seeds), chem, cfg


def test_pickup_place_and_dig_change_both_bodies_exposure():
    state, weather, chem, cfg = _winter()
    legacy = Weather.prepare(replace(weather.climate, dynamic_shelter=False), state.cells, chem, [1])
    assert legacy.apply(state)[0].cells.temp[0, 10, 3, 10] == -3

    def act(current, verb):
        command = torch.zeros(1, 2, 13)
        command[0, 0, 7 + verb] = 1
        exposed, _ = weather.apply(current)
        after, _, events = resolve_step(exposed, command, None, chem, cfg, record_events=True)
        return after, events[-1]

    carrying, _ = act(state, 2)
    assert carrying.bodies.inv_has[0, 0, 0]
    assert weather.apply(carrying)[0].cells.temp[0, 10, 3, 10] == -3
    built, edits = act(carrying, 3)
    assert edits[1][0, 0]
    sheltered, shadow = weather.apply(built)
    assert sheltered.cells.temp[0, 10, 3, 10] == 14.25
    assert sheltered.cells.temp[0, 10, 4, 10] == -3
    assert sheltered.cells.temp[0, 8, 3, 10] == -3
    torch.testing.assert_close(climate._at(shadow, built.bodies.pos), torch.tensor([[1.0, 6 / 7]]))
    reversed_wind, _ = weather.apply(built.replace(step=built.step + 80))
    assert reversed_wind.cells.temp[0, 10, 3, 10] == -3
    assert reversed_wind.cells.temp[0, 8, 3, 10] == 14.25
    for _ in range(2):
        built, edits = act(built, 4)
        assert not edits[0].any()
        assert weather.apply(built)[0].cells.temp[0, 10, 3, 10] == 14.25
    removed, edits = act(built, 4)
    assert edits[0][0, 0]
    assert weather.apply(removed)[0].cells.temp[0, 10, 3, 10] == -3


def test_crops_and_liquids_cannot_block_the_wind():
    state, weather, chem, _ = _winter()
    for kind in ("fruit", "plant", "seed", "water"):
        state.cells.material[0, 9, 3, 10] = chem.names.index(kind)
        exposed, shadow = weather.apply(state)
        assert not shadow[0, 10, 3, 10]
        assert exposed.cells.temp[0, 10, 3, 10] == -3


def test_protection_prevents_cold_damage_without_an_energy_bonus():
    state, weather, chem, cfg = _winter()
    state.bodies.body_temp.fill_(cfg.body.temp_comfort_lo)
    idle = torch.zeros(1, 2, 13)

    def wait(initial):
        exposed, _ = weather.apply(initial)
        after, _, _ = resolve_step(exposed, idle, None, chem, cfg)
        return after.bodies

    sheltered = wait(state)
    state.cells.material[0, 9, 3, 10] = chem.names.index("air")
    exposed = wait(state)
    assert (sheltered.body_temp > exposed.body_temp).all()
    assert (sheltered.health > exposed.health).all()
    assert torch.equal(sheltered.energy, exposed.energy)
