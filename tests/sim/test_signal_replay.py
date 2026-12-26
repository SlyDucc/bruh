"""Check vocal action costs against the physical state and the original JAX rollout."""

import jax
import numpy as np

from evolutionary_neural_networks.matter.agents import BodyConfig
from evolutionary_neural_networks.matter.scripted import RandomAgent
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, resolve_step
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
