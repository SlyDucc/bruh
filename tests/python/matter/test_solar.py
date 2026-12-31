"""Check the optional solar buffers and their physical effect through the native step."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import _buffers, environment, native
from evolutionary_neural_networks.sim_adapter.agents.senses import SPATIAL_CHANNELS
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.fields import HEAT_FIELDS, POSE_WIDTH, HeatExchange, signal_width
from evolutionary_neural_networks.tensors import tree_leaves


@pytest.fixture(params=["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def device(request):
    with torch.device(request.param):
        yield torch.empty(0).device


def _worlds(*, continuous=False, ticks=0):
    config = WorldConfig(Config(8, 8, 8), max_agents=2, physics_ticks=ticks)
    chem = compile_catalog()
    keys = rng.split(rng.key(211), 4).reshape(2, 2, 2)
    spawn = torch.tensor([[3, 1, 3], [5, 1, 5]], dtype=torch.int32).expand(2, 2, 2, 3)
    state = environment.reset(config, chem, keys, spawn)
    state.cells.light.fill_(1.0)
    state.cells.light[..., 5, 1, 5] = 0.5
    state.bodies.facing.zero_()
    rows = state.bodies.alive.shape
    if continuous:
        state = state._replace(bodies=state.bodies.replace(pose=torch.zeros(*rows, POSE_WIDTH)))
    action = environment.Actions(
        torch.zeros(*rows, 7 if continuous else 6),
        torch.zeros(rows, dtype=torch.uint8),
        torch.zeros(*rows, signal_width(config.body)),
    )
    heat = HeatExchange(
        torch.full((2, 2), 20.0),
        torch.zeros(2, 2, dtype=torch.int32),
        torch.empty(*rows, len(HEAT_FIELDS)),
        reach=3,
        insulation=1.0,
        simultaneous=True,
        solar=torch.tensor([[0.0, 0.5], [0.75, 1.0]]).T,
        solar_gain=torch.full(rows, -1.0),
    )
    return state, action, chem, config, heat


def _identical(a, b):
    for left, right in zip(tree_leaves(a), tree_leaves(b), strict=True):
        assert (left.shape, left.dtype, left.device) == (right.shape, right.dtype, right.device)
        assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("active", [False, True])
def test_solar_buffers_preserve_every_feedback_layout(device, continuous, active):
    state, actions, chem, cfg, heat = _worlds(continuous=continuous)
    state.bodies.alive[1, 1, 1] = False
    alive = state.bodies.alive
    if active:
        heat = replace(heat, effort=torch.full(alive.shape, 0.5), active_cost=torch.empty(alive.shape), max_active=0.25)
    bite = torch.full((*alive.shape, SPATIAL_CHANNELS), -2.0)
    frame, _, _, snapshot = environment.step_with_metrics(
        state, actions, chem, cfg, heat=heat, snapshot=True, record_events=True, bite_samples=bite
    )
    assert frame.key.device == device
    expected = alive * heat.solar[..., None] * torch.tensor([1.0, 0.5])
    assert torch.equal(heat.solar_gain, expected)
    generated = alive * (cfg.body.life_cost + (0.125 if active else 0.0))
    if active:
        assert torch.equal(heat.active_cost, alive * 0.125)
    assert heat.readings.shape[-1] == 7
    assert torch.equal(heat.readings[..., HEAT_FIELDS.index("generated")], generated)
    assert torch.equal(frame.bodies.body_temp, state.bodies.body_temp + generated + expected)
    assert torch.equal(frame.bodies.energy, state.bodies.energy - generated)
    assert bite.eq(-2).all()
    assert (snapshot[1].pose is not None) == continuous
    without_output = replace(heat, solar_gain=None)
    _identical(frame, environment.step(state, actions, chem, cfg, heat=without_output))


def test_omitted_solar_and_explicit_night_match_exactly(device):
    state, actions, chem, cfg, heat = _worlds(continuous=True, ticks=1)
    old = replace(heat, solar=None, solar_gain=None)
    original = environment.step(state, actions, chem, cfg, heat=old)
    assert original.key.device == device
    for solar in (None, torch.zeros_like(heat.outdoor), torch.tensor([[-1.0, torch.inf], [-torch.inf, torch.nan]])):
        heat.solar_gain.fill_(-1)
        current = environment.step(state, actions, chem, cfg, heat=replace(heat, solar=solar))
        _identical(original, current)
        assert heat.solar_gain.eq(0).all()


def _canopy(cells, chem):
    cells[..., 5, 1:3, 3] = chem.names.index("wood")
    cells[..., 4, 2, 3] = chem.names.index("wood")


def test_crossing_a_canopy_uses_the_destination_cell(device):
    state, actions, chem, cfg, heat = _worlds(ticks=1)
    _canopy(state.cells.material, chem)
    actions.motion[..., 0, 1] = 1
    inside = environment.step(state, actions, chem, cfg, heat=heat)
    assert inside.key.device == device
    assert inside.bodies.pos[..., 0, 0].eq(4).all()
    assert heat.solar_gain[..., 0].eq(0).all()
    actions.motion[..., 0, 1] = -1
    outside = environment.step(inside, actions, chem, cfg, heat=heat)
    assert outside.bodies.pos[..., 0, 0].eq(3).all()
    assert torch.equal(heat.solar_gain[..., 0], heat.solar)


def test_heat_damage_distinguishes_sun_night_and_shade():
    state, actions, chem, cfg, heat = _worlds(ticks=1)
    for daylight in range(2):
        _canopy(state.cells.material[daylight, 1], chem)
    state.bodies.pos[..., 0, 0] = 4
    state.cells.temp.fill_(30)
    heat = replace(
        heat, solar=torch.tensor([[0.0, 0.0], [0.85, 0.85]]), outdoor=torch.full((2, 2), 30.0), insulation=0.25
    )
    for _ in range(120):
        state = environment.step(state, actions, chem, cfg, heat=heat)
    assert state.bodies.alive[..., 0].tolist() == [[True, True], [False, True]]
    assert state.bodies.energy[1, 0, 0] > 0
    assert state.bodies.health[1, 1, 0] == cfg.body.max_health


def test_solar_buffer_contract():
    state, actions, chem, cfg, heat = _worlds()
    malformed = [
        replace(heat, solar=heat.solar.double()),
        replace(heat, solar=heat.solar[0]),
        replace(heat, solar_gain=heat.outdoor),
        replace(heat, solar_gain=heat.solar_gain.bfloat16()),
        replace(heat, solar_gain=heat.solar_gain.transpose(0, 1)),
    ]
    for request in malformed:
        with pytest.raises(ValueError, match="solar"):
            environment.step(state, actions, chem, cfg, heat=request)


@pytest.mark.parametrize("advertised", [None, 2])
def test_older_feedback_adapter_cannot_mistake_light_for_pose(monkeypatch, advertised):
    state, actions, chem, cfg, heat = _worlds()
    original = _buffers.function

    def older(name, *args):
        if name != "bruh_solar_version":
            return original(name, *args)
        if advertised is None:
            raise AttributeError(name)
        return lambda: advertised

    _buffers._require_solar.cache_clear()
    monkeypatch.setattr(_buffers, "function", older)
    environment.step(state, actions, chem, cfg, heat=replace(heat, solar=None, solar_gain=None))
    for request in (replace(heat, solar_gain=None), replace(heat, solar=None)):
        with pytest.raises(RuntimeError, match="Incompatible Sim solar"):
            environment.step(state, actions, chem, cfg, heat=request)
