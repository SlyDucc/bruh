"""Compare the learning readout and the sandbox edit boundary with Sim's uninstrumented public step."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter import environment, native
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig, compute_grounded
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.sim_adapter.step import pass_rates_for_ticks, run_ticks
from evolutionary_neural_networks.tensors import tree_leaves, tree_map


@pytest.fixture(params=["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def device(request):
    with torch.device(request.param):
        yield torch.empty(0).device


def _same_bytes(left, right):
    for a, b in zip(tree_leaves(left), tree_leaves(right), strict=True):
        assert (a.shape, a.dtype, a.device) == (b.shape, b.dtype, b.device)
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def _before(chem, cfg):
    key = rng.split(rng.key(37), 6).reshape(2, 3, 2)
    spawn = torch.tensor([[1, 1, 3], [3, 1, 3], [4, 1, 3], [5, 1, 2]], dtype=torch.int32).expand(2, 3, 4, 3)
    state = environment.reset(cfg, chem, key, spawn)
    b = state.bodies
    b.facing[:] = torch.tensor([0, 2, 1, 1])
    b.energy[:] = torch.tensor([149.9, 0.01, 79.5, 100.0])
    b.health[0, 1, 2] = 0.01
    b.alive[1, 0, 1] = False
    b.inv_has[..., 2, 1] = True
    b.inv_mat[..., 2, 1] = chem.names.index("rot")
    state.cells.material[..., 2, 1, 3] = chem.names.index("fruit")
    state.cells.material[..., 5, 1, 3] = chem.names.index("soil")
    state.cells.material[..., 2, 4, 2] = chem.names.index("water")
    return state


def _commands(step, rows, channels):
    if step == 0:
        motion = torch.zeros(*rows, 6)
        interaction = torch.tensor([1, 1, 1, 4], dtype=torch.uint8).expand(*rows)
        signal = torch.zeros(*rows, channels)
    else:
        a, b, c = rng.split(rng.key(step), 3)
        motion = rng.uniform(a, (*rows, 6), minval=-1.2, maxval=1.2)
        interaction = rng.randint(b, rows, 0, 6, torch.uint8)
        signal = rng.uniform(c, (*rows, channels), minval=-1.0, maxval=1.0)
    return environment.Actions(motion, interaction, signal)


def _check_snapshot(before, actions, chem, cfg, expected, clock, snapshot):
    result, _, physics_key, next_key = environment.act(
        before.cells, before.bodies, actions, chem, cfg.body, before.key, record_events=True
    )
    _same_bytes(result, snapshot)
    rates = pass_rates_for_ticks(cfg.physics_ticks) if cfg.use_pass_rates else None
    cells = run_ticks(result[0], chem, physics_key, before.tick, cfg.physics_ticks, rates=rates, rate_tick=clock)
    bodies = environment.settle(result[1], cells, chem, cfg.body)
    _same_bytes((cells, bodies, next_key), (expected.cells, expected.bodies, expected.key))


@pytest.mark.parametrize(
    ("ticks", "flow", "rates"), [(0, False, False), (1, False, True), (4, True, True), (2, True, False)]
)
def test_learning_preserves_every_field(device, ticks, flow, rates):
    body = BodyConfig(inventory_size=3, signal_channels=4)
    cfg = WorldConfig(Config(8, 8, 8), body, 4, ticks, use_pass_rates=rates, fluid_flow=flow)
    chem = compile_catalog()
    state = _before(chem, cfg)
    assert state.key.device == device
    original = tree_map(torch.clone, state)
    for index in range(8):
        actions = _commands(index, state.bodies.alive.shape, body.signal_channels)
        clock = torch.arange(6, dtype=torch.int32).reshape(2, 3) + index
        expected = environment.step(state, actions, chem, cfg, clock)
        observed, meals, costs, snapshot = environment.step_with_metrics(
            state, actions, chem, cfg, clock, record_events=True
        )
        _same_bytes(observed, expected)
        if index == 0:
            _same_bytes(original, state)
            assert (meals[..., :2].sum(-1) == 60).all()
            assert (meals[..., 2] == 0).all()
            assert (costs[..., 2] == body.life_cost + body.eat_cost).all()
            assert (snapshot[1].health[..., 2] < state.bodies.health[..., 2]).all()
            _check_snapshot(state, actions, chem, cfg, expected, clock, snapshot)
        lean, credit, charges, empty = environment.step_with_metrics(state, actions, chem, cfg, clock, snapshot=False)
        assert empty == ()
        _same_bytes((lean, credit, charges), (expected, meals, costs))
        state = expected


def test_grounding_after_edits_checks_world_bounds(device):
    chem = compile_catalog()
    cfg = WorldConfig(Config(8, 8, 8), BodyConfig(inventory_size=3, signal_channels=4), max_agents=4)
    state = environment.reset(cfg, chem, rng.split(rng.key(0), 2))
    spots = torch.tensor([[2, 4, 2], [2, 3, 2], [8, 1, 2], [2, 3, -1]], dtype=torch.int32)
    bodies = state.bodies.replace(pos=spots.expand(2, 4, 3))
    bodies.alive[1, 1] = False
    state.cells.material[1, 2, 3, 2] = chem.names.index("water")
    grounded = compute_grounded(bodies, state.cells, chem)
    expected = torch.tensor([[True, False, False, False], [False, True, False, False]], device=device)
    torch.testing.assert_close(grounded, expected)


def test_held_meal_with_negative_gain_and_no_poison(device):
    chem = compile_catalog()
    fruit = chem.names.index("fruit")
    energy = chem.energy.clone()
    energy[fruit] = -3.25
    chem = chem.replace(energy=energy)
    cfg = WorldConfig(Config(8, 8, 8), max_agents=1, physics_ticks=0)
    before = environment.reset(cfg, chem, rng.key(0))
    before.bodies.inv_mat.fill_(fruit)
    before.bodies.inv_has.fill_(True)
    cmd = environment.Actions(torch.zeros(1, 6), torch.ones(1, dtype=torch.uint8), torch.zeros(1, 1))
    result, credit, cost, snapshot = environment.step_with_metrics(before, cmd, chem, cfg)
    _same_bytes(result, environment.step(before, cmd, chem, cfg))
    assert credit.item() == 0
    assert cost.item() == pytest.approx(0.35)
    assert snapshot[1].energy.item() == pytest.approx(96.4)


def test_reject_malformed_commands_before_native_call(chem):
    cfg = WorldConfig(Config(8, 8, 8), max_agents=2)
    state = environment.reset(cfg, chem, rng.key(0))
    cmd = environment.Actions(torch.zeros(2, 6), torch.ones(2, dtype=torch.uint8), torch.zeros(2, 1))
    with pytest.raises(ValueError, match="interaction"):
        environment.step(state, cmd._replace(interaction=cmd.interaction.float()), chem, cfg)
    with pytest.raises(ValueError, match="signal"):
        environment.step_with_metrics(state, cmd._replace(signal=torch.zeros(2, 2)), chem, cfg)
    with pytest.raises(ValueError, match="inventory|inv_mat"):
        environment.step(state, cmd, chem, replace(cfg, body=BodyConfig(inventory_size=2)))
    with pytest.raises(ValueError, match="invalid tick count"):
        environment.step_with_metrics(state, cmd, chem, replace(cfg, physics_ticks=-1))
    with pytest.raises(ValueError, match="invalid tick count"):
        environment.step(state, cmd, chem, replace(cfg, physics_ticks=2**32))
    with pytest.raises(ValueError, match="motion"):
        environment.step(state, cmd._replace(motion=None), chem, cfg)
    with pytest.raises(ValueError, match="key"):
        environment.step_with_metrics(state._replace(key=None), cmd, chem, cfg)
