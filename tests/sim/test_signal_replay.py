"""Check vocal action costs and replay hearing with unused body slots."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _rounding_oracle import archive_fuses, expect_fused, multiply_add

from evolutionary_neural_networks.matter.agents import BodyConfig
from evolutionary_neural_networks.matter.scripted import RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig, environment, init_world, resolve_step
from sim import native
from sim.cells import Config
from sim.chemistry import compile_catalog


def test_vocal_cost_matches_replay():
    """A low initial reserve exposes a one-bit rounding difference after the move and signal."""
    chem = compile_catalog()
    body = BodyConfig(initial_energy=1.0, signal_channels=2)
    cfg = WorldConfig(Config(6, 6, 6), body=body, max_agents=2, physics_ticks=1)
    state = init_world(cfg, chem, RandomAgent(), jax.random.key(55))
    scores = np.zeros((2, 2, 14), np.float32)
    scores[0, 0, [1, 6, 13]] = [1.0, 0.58898574, -0.73634106]
    scores[0, 1, 6] = 0.200053

    def replay():
        def advance(s, logits):
            after, food, actions = resolve_step(s, logits, s.brain_carry, chem, cfg, record_events=True)
            return after, (after.bodies, food, after.last_reward_delta, *actions[1:])

        return jax.jit(lambda s, x: jax.lax.scan(advance, s, x))(state, scores)[1]

    def check(result, fused):
        bodies, food, feedback, acted, costs, _ = result
        prior = np.full((2, 2), body.life_cost, np.float32)
        prior[0, 0] += np.float32(body.move_cost)
        strength = np.abs(scores[:, :, [6, 13]]).sum(axis=-1)
        expected = multiply_add(body.signal_cost, strength, prior, fused=fused)
        energy = np.empty_like(expected)
        before = np.full(2, body.initial_energy, np.float32)
        for tick in range(2):
            energy[tick] = before - expected[tick]
            np.testing.assert_array_equal(feedback[tick], (energy[tick] - before) + expected[tick])
            before = energy[tick]
        np.testing.assert_array_equal(costs, expected)
        np.testing.assert_array_equal(acted.energy, energy)
        np.testing.assert_array_equal(bodies.energy, energy)
        np.testing.assert_array_equal(food, 0)

    with native.reference():
        check(replay(), archive_fuses())
    check(replay(), expect_fused())


@pytest.mark.parametrize(("channels", "parallel"), [(0, False), (1, False), (1, True), (2, True)])
def test_signal_rounding_matches_the_native_action(channels, parallel):
    """Only reductions and masked signals use the replay option in the native action."""
    chem = compile_catalog()
    body = BodyConfig(initial_energy=1.0, signal_channels=channels, parallel_actions=parallel)
    cfg = WorldConfig(Config(6, 6, 6), body=body, max_agents=2, physics_ticks=1)
    state = init_world(cfg, chem, RandomAgent(), jax.random.key(55))
    scores = np.zeros((2, 13 + max(0, channels - 1)), np.float32)
    scores[:, 6] = 0.200053

    def step(s, x):
        return resolve_step(s, x, s.brain_carry, chem, cfg, record_events=True)

    lowered = jax.jit(step).lower(state, scores)
    assert "@sim_step" in lowered.as_text()
    after, _, (_, acted, costs, _) = lowered.compile()(state, scores)
    fused = expect_fused() and (channels > 1 or (channels == 1 and parallel))
    expected = multiply_add(body.signal_cost, scores[:, 6], body.life_cost, fused=fused)
    np.testing.assert_array_equal(costs, expected)
    np.testing.assert_array_equal(acted.energy, np.float32(1.0) - expected)
    np.testing.assert_array_equal(after.bodies.energy, acted.energy)


def _hear(chem, calls, capacity, *, allow_hear=True):
    body = BodyConfig(signal_channels=2, hearing_radius=12.0, allow_hear=allow_hear)
    cfg = WorldConfig(Config(8, 6, 28), body=body, max_agents=capacity)
    live = len(calls)
    positions = [(3, 1, 3), (3, 1, 24), (2, 1, 3), (3, 1, 21)][:live]
    positions.extend((1, 1, i + 1) for i in range(capacity - live))
    state = environment.reset(cfg, chem, jax.random.key(17), spawn_pos=positions)
    signal = state.bodies.signal.at[:live].set(jnp.asarray(calls, jnp.float32))
    bodies = state.bodies.replace(alive=jnp.arange(capacity) < live, signal=signal)
    readings = environment.observe(state._replace(bodies=bodies), chem, body)
    ears = np.asarray(readings.scalar[:, 16:])
    assert np.isfinite(ears).all()
    np.testing.assert_array_equal(ears[live:], 0)
    return ears[:live]


def test_unused_slots_do_not_change_hearing():
    """Place two different sums near 0.1, where the scripted listener switches direction."""
    chem = compile_catalog()
    calls = [(0, 0), (0.276, 0), (0, 0.2507), (0, -0.3277)]
    heard = _hear(chem, calls, 4)
    expected = np.tanh([0.276 / (1 + 21 / 12), 0.2507 / (1 + 1 / 12) - 0.3277 / (1 + 18 / 12)])
    np.testing.assert_allclose(heard[0, :2], expected, rtol=1e-5)
    for capacity in (9, 10):
        assert _hear(chem, calls, capacity).tobytes() == heard.tobytes()


def test_solitary_listener_hears_the_same_silence_with_an_empty_slot():
    chem = compile_catalog()
    calls = [(-0.5, 0.5)]
    alone = _hear(chem, calls, 1)
    np.testing.assert_array_equal(alone, 0)
    assert alone.tobytes() == _hear(chem, calls, 2).tobytes()


def test_deaf_listeners_cannot_read_signal_or_direction_sign_bits():
    ears = _hear(compile_catalog(), [(0.5, -0.5), (-0.5, 0.5)], 2, allow_hear=False)
    assert ears.tobytes() == bytes(ears.nbytes)
