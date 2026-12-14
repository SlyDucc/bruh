"""Sandbox edits isolate agent rewards and commit pass settings together."""

import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.viewer.sandbox.sim import SandboxSimConfig, SandboxSimulation

pytestmark = pytest.mark.xdist_group("world")


@pytest.fixture
def sim():
    return SandboxSimulation(SandboxSimConfig(size_x=8, size_y=8, size_z=8, preset=None, warmup=False))


def _spawn(sim, slot):
    sim.control({"action": "spawn_agent", "kind": "random", "slot": slot, "x": 3 + slot, "y": 4, "z": 4})


def test_replacement_first_observation_and_neighbor_reward(sim, monkeypatch):
    _spawn(sim, 0)
    _spawn(sim, 1)
    sim._last_reward = sim._last_reward.at[:2].set(jnp.array([3.0, 7.0]))
    sim.control({"action": "remove_agent", "slot": 0})
    assert sim._kinds[0] is None and 0 not in sim._brains
    np.testing.assert_array_equal(sim._last_reward[:2], [0, 7])
    # A slot left vacant by a death can still contain a terminal reward.
    sim._last_reward = sim._last_reward.at[0].set(-5)
    _spawn(sim, 0)
    observed = {}

    def capture(slot, brain):
        def apply(params, carry, obs):
            observed[slot] = float(obs.reward_delta)
            return BrainAction(logits=jnp.zeros(13)), carry

        return apply

    monkeypatch.setattr(sim, "_brain_logits_vmap", lambda *_: None)
    monkeypatch.setattr(sim, "_brain_apply", capture)
    features = jnp.zeros((sim._capacity, 1))
    sim._brain_logits(sim._bodies.alive, features, features, features)
    assert observed == {0: 0.0, 1: 7.0}


@pytest.mark.parametrize("action", ["clear_agents", "reset"])
def test_clear_and_reset_discard_agent_state(sim, action):
    _spawn(sim, 0)
    sim._last_reward = jnp.ones_like(sim._last_reward)
    if action == "reset":
        sim.reset_state()
    else:
        sim.control({"action": action})
    assert not sim._brains and sim._kinds == [None] * sim._capacity
    assert not np.any(sim._bodies.alive)
    assert not np.any(sim._last_reward)


def test_invalid_rates_do_not_change_enabled_flags(sim):
    enabled, rates = sim._pass_enabled, sim._pass_rates
    with pytest.raises(ValueError, match="rate"):
        sim.control({"action": "passes", "enabled": [False] * len(enabled), "rates": [0] * len(rates)})
    assert (sim._pass_enabled, sim._pass_rates) == (enabled, rates)
