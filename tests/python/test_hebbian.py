"""The Hebbian brain: zero weights at birth, the learning rule, and its place in worlds and the arena."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from world.structs import AgentObservation  # noqa: E402

from evolutionary_neural_networks.brains.hebbian import HebbianBrain  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _brain():
    return HebbianBrain(food_world_config(num_agents=16, map_size=16, seed=0))


def _obs(brain, energy, food_at=None):
    obs = AgentObservation.dummy_obs(brain.config)
    side = 2 * brain.config["TERRAIN_VIEW_RANGE"] + 1
    grid = np.zeros((side, 7, side), np.float32)
    if food_at is not None:
        grid[food_at[0], 0, food_at[1]] = 32.0
    self_obs = obs.self.at[0].set(jnp.log(energy + 1e-4))
    return AgentObservation(jnp.asarray(grid.reshape(-1)), obs.agents, obs.bots, self_obs)  # a field is named self


def _genome(brain, b=0.0, e=0.0, noise=1e-6, trace=0.0, eta=0.1):
    """A rule with only the B and E terms, no decay, and a chosen trace and noise."""
    g = brain.init(jax.random.PRNGKey(0), None, None)
    for layer in ("l1", "l2"):
        n = g[layer]["abcde"].shape[1]
        g[layer] = {
            "abcde": jnp.stack([jnp.zeros(n), jnp.full(n, b), jnp.zeros(n), jnp.zeros(n), jnp.full(n, e)]),
            "log_eta": jnp.log(eta),
            "logit_trace": jnp.asarray(-30.0 if trace == 0.0 else np.log(trace / (1 - trace))),
            "log_decay": jnp.asarray(-80.0),
            "log_noise": jnp.log(noise),
        }
    return g


def test_genome_is_small_and_weights_start_at_zero() -> None:
    brain = _brain()
    carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    genome = brain.init(jax.random.PRNGKey(2), carry, None)
    assert sum(x.size for x in jax.tree.leaves(genome)) < 300
    assert not np.any(np.asarray(carry["w1"])) and not np.any(np.asarray(carry["w2"]))


def test_no_learning_when_energy_changes_as_expected() -> None:
    """Energy that falls by exactly the cost of living (the starting baseline) gives M = 0."""
    brain = _brain()
    g, carry = _genome(brain, b=1.0), brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    for k in range(3):
        _, carry = brain.apply(g, carry, _obs(brain, 30.0 - 0.25 * k, food_at=(4, 5)))
    assert np.allclose(np.asarray(carry["w1"]), 0.0, atol=1e-5)  # the trace builds up, but M stays 0


def test_more_energy_strengthens_the_inputs_that_were_active() -> None:
    """B term: after a step with food in view, a rise in energy strengthens the weights from that input."""
    brain = _brain()
    g, carry = _genome(brain, b=1.0), brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    _, carry = brain.apply(g, carry, _obs(brain, 30.0, food_at=(4, 5)))  # first step: M = 0, trace = B pre
    _, carry = brain.apply(g, carry, _obs(brain, 36.0))  # it ate: about +6 in one step, M > 0
    w1 = np.asarray(carry["w1"])
    food_input = 4 * 9 + 5
    assert np.all(w1[:, food_input] > 0)  # the input that was on grew for every hidden neuron
    assert np.allclose(np.delete(w1, [food_input, w1.shape[1] - 2, w1.shape[1] - 1], axis=1), 0.0)
    # Less energy weakens it instead.
    carry2 = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
    _, carry2 = brain.apply(g, carry2, _obs(brain, 30.0, food_at=(4, 5)))
    _, carry2 = brain.apply(g, carry2, _obs(brain, 10.0))
    assert np.all(np.asarray(carry2["w1"])[:, food_input] < 0)


def test_a_birth_is_a_reward_and_its_cost_is_not_a_loss() -> None:
    """After a birth, M = +1 even though the parent lost the birth cost; a failed request is no birth."""
    brain = _brain()
    c = brain.config
    g = _genome(brain, b=1.0)

    def after_request(energy_before):
        carry = brain.initialize_carry(jax.random.PRNGKey(1), (64,))
        _, carry = brain.apply(g, carry, _obs(brain, energy_before, food_at=(4, 5)))
        paid = c["REPRODUCE_COST"] if energy_before >= c["REPRODUCE_THRESHOLD"] else 0.0
        obs = _obs(brain, energy_before - paid)
        obs = AgentObservation(obs.grid, obs.agents, obs.bots, obs.self.at[4 + 5].set(1.0))  # it asked to reproduce
        _, after = brain.apply(g, carry, obs)
        return carry, after

    food_input = 4 * 9 + 5
    carry, after = after_request(c["REPRODUCE_THRESHOLD"] + 4.0)
    w = np.asarray(after["w1"])[:, food_input]
    np.testing.assert_allclose(w, 0.1 * 1.0 * np.asarray(carry["e1"])[:, food_input], rtol=1e-5)  # eta * M(=1) * e
    assert np.all(w > 0) and float(after["baseline"]) == float(carry["baseline"])
    _, failed = after_request(c["REPRODUCE_THRESHOLD"] - 4.0)  # no child, no cost: energy unchanged
    assert np.all(np.abs(np.asarray(failed["w1"])[:, food_input]) < np.abs(w).min() / 10)


def test_node_perturbation_reinforces_the_noise_that_paid() -> None:
    """E term: after positive M, each weight moves in the direction of the noise its neuron had."""
    brain = _brain()
    g, carry = _genome(brain, e=1.0, noise=0.5), brain.initialize_carry(jax.random.PRNGKey(3), (64,))
    _, carry1 = brain.apply(g, carry, _obs(brain, 30.0, food_at=(2, 2)))
    _, carry2 = brain.apply(g, carry1, _obs(brain, 36.0))
    bias = brain.n_in - 1
    noise_sign = np.sign(np.asarray(carry1["e1"])[:, bias])  # e1[:, bias] = E * noise * 1
    assert np.all(np.sign(np.asarray(carry2["w1"])[:, bias]) == noise_sign)


def _run(shares, steps=60):
    from evolutionary_neural_networks.world import stepper

    config = food_world_config(food={"FOOD_SPAWN_PER_STEP": 4}, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares=shares)
    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    return jax.jit(lambda s: jax.lax.fori_loop(0, steps, lambda _, s: world.step(s, None)[0], s))(ws)


def test_hebbian_agents_learn_in_the_world() -> None:
    a = _run({"hebbian": 1.0}).agent_states
    alive = np.asarray(a.alive)
    w1 = np.asarray(a.hidden_state_params["hebbian"]["w1"])
    assert alive.any() and np.all(np.isfinite(w1))
    assert np.abs(w1[alive]).max() > 0  # their weights moved away from zero during life


def test_every_newborn_starts_from_zero() -> None:
    """At every step, children and random agents start with zero weights and no energy seen."""
    from evolutionary_neural_networks.world import stepper

    food = {"FOOD_SPAWN_PER_STEP": 4, "REPRODUCE_THRESHOLD": 40.0, "REPRODUCE_COST": 36.0}  # births come soon
    config = food_world_config(food=food, num_agents=16, map_size=16, seed=0)
    world = build_world(config, food=True, shares={"hebbian": 1.0})

    def body(s, _):
        s, _ = world.step(s, None)
        a, carry = s.agent_states, s.agent_states.hidden_state_params["hebbian"]
        newborn = a.alive & (a.age == 0)
        w = jnp.abs(carry["w1"]).max(axis=(1, 2)) + carry["started"]
        return s, (newborn.sum(), jnp.where(newborn, w, 0.0).max())

    ws = stepper.make_init(world)(jax.random.PRNGKey(0))
    _, (born, worst) = jax.jit(lambda s: jax.lax.scan(body, s, None, 300))(ws)
    assert int(born.sum()) > 0 and float(worst.max()) == 0.0


def test_hebbian_and_lstm_share_a_world() -> None:
    a = _run({"lstm": 0.5, "hebbian": 0.5}).agent_states
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree.leaves(a.hidden_state_params["hebbian"]))


def test_arena_scores_a_hebbian_genome() -> None:
    from evolutionary_neural_networks.bench.arena import Arena

    arena = Arena(food_world_config(num_agents=16, map_size=16), ("hebbian",), steps=50)
    template = arena.template(jax.random.PRNGKey(0))
    res = arena.run([arena.genome("hebbian", template)], seeds=[0, 1], batch=2)
    assert np.all(np.isfinite(res.food)) and np.all(np.isfinite(res.final_energy))  # it runs; no score claimed
