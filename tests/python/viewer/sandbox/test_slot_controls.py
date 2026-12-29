"""Sandbox edits isolate agent rewards and commit pass settings together."""

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainConfig
from evolutionary_neural_networks.tensors import tree_leaves, updated
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

pytestmark = pytest.mark.xdist_group("world")


@pytest.fixture
def sim():
    return SandboxSimulation(SandboxSimConfig(size_x=8, size_y=8, size_z=8, preset=None))


def _spawn(sim, slot):
    sim.control({"action": "spawn_agent", "kind": "random", "slot": slot, "x": 3 + slot, "y": 4, "z": 4})


def test_sandbox_remembers_a_bite_to_the_side_instead_of_the_front_cell(sim):
    sim.control({"action": "spawn_agent", "kind": "random", "slot": 0, "x": 3, "y": 1, "z": 4})
    state = sim._state
    brain = GrowingBrain(BrainConfig(retina=True, hidden_max=0, lifetime_rigl=False))
    params = brain.init(rng.key(1), None, None)
    state._brains[0] = brain, params, brain.initialize_carry(rng.key(2), None)
    state.bodies.facing[0] = 0
    fruit = state.chem.names.index("fruit")
    state.cells.material[3, 1, 5] = fruit
    state.cells.material[4, 1, 4] = state.chem.names.index("air")

    def eat_on_right(_params, carry, obs):
        logits = torch.zeros(13)
        logits[[5, 8]] = 1
        return BrainAction(logits), {**carry, "ret_input": obs.aim_features}

    brain.apply = eat_on_right
    sim.step_once()
    assert state.last_reward[0] > 40
    sample = state._brains[0][2]["ret_input"]
    torch.testing.assert_close(sample[:3], state.chem.color[fruit].float() / 255)


def test_replacement_first_observation_and_neighbor_reward(sim, monkeypatch):
    _spawn(sim, 0)
    _spawn(sim, 1)
    sim._state._last_reward[:2] = torch.tensor([3.0, 7.0])
    sim.control({"action": "remove_agent", "slot": 0})
    assert sim._state._kinds[0] is None and 0 not in sim._state._brains
    assert sim._state._last_reward[:2].tolist() == [0, 7]
    # A slot left vacant by a death can still contain a terminal reward.
    sim._state._last_reward = updated(sim._state._last_reward, 0, -5)
    _spawn(sim, 0)

    def echo(params, carry, obs):
        return BrainAction(logits=obs.reward_delta.expand(13)), carry

    monkeypatch.setattr(type(sim._state._brains[0][0]), "apply", lambda self, *args: echo(*args))
    senses = [torch.zeros((sim._state.capacity, *shape)) for shape in ((54, 10), (16,), (10,))]
    logits = sim._brains.logits(sim._state.bodies.alive.cpu().numpy(), *senses)
    assert logits[:2, 0].tolist() == [0.0, 7.0]


@pytest.mark.parametrize("action", ["clear_agents", "reset"])
def test_clear_and_reset_discard_agent_state(sim, action):
    _spawn(sim, 0)
    sim._state._last_reward = torch.ones_like(sim._state._last_reward)
    if action == "reset":
        sim.reset_state()
    else:
        sim.control({"action": action})
    assert not sim._state._brains and sim._state._kinds == [None] * sim._state._capacity
    assert not sim._state._bodies.alive.any()
    assert not sim._state._last_reward.any()


def test_invalid_rates_do_not_change_enabled_flags(sim):
    enabled, rates = sim._state._pass_enabled, sim._state._pass_rates
    with pytest.raises(ValueError, match="rate"):
        sim.control({"action": "passes", "enabled": [False] * len(enabled), "rates": [0] * len(rates)})
    assert (sim._state._pass_enabled, sim._state._pass_rates) == (enabled, rates)


@pytest.mark.slow
def test_seeded_replay_preserves_arrays(sim):

    def replay():
        sim.reset_state(seed=42)
        _spawn(sim, 0)
        for _ in range(3):
            sim.step_once()
        owner = sim._state
        return tree_leaves((owner._cells, owner._bodies, owner._last_reward, owner._rng_key))

    first = replay()
    second = replay()
    for left, right in zip(first, second, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
