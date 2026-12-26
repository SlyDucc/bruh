"""Check vocal action costs and replay hearing with unused body slots."""

import jax
import jax.numpy as jnp
import numpy as np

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

    with native.reference():
        _, expected_food, expected_feedback, _, expected_costs, _ = replay()
    bodies, food, feedback, acted, costs, _ = replay()
    np.testing.assert_array_equal(acted.energy, bodies.energy)
    np.testing.assert_array_equal(costs, expected_costs)
    np.testing.assert_array_equal(food, expected_food)
    np.testing.assert_array_equal(feedback, expected_feedback)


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
