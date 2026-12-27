"""Sandbox edits isolate agent rewards and commit pass settings together."""

import pytest
import torch

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.tensors import tree_leaves, updated
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

pytestmark = pytest.mark.xdist_group("world")


@pytest.fixture
def sim():
    return SandboxSimulation(SandboxSimConfig(size_x=8, size_y=8, size_z=8, preset=None))


def _spawn(sim, slot):
    sim.control({"action": "spawn_agent", "kind": "random", "slot": slot, "x": 3 + slot, "y": 4, "z": 4})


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
