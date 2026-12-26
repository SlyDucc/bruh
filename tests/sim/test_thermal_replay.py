"""Check healing and survival in native steps and split body updates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.world import WorldConfig, environment, settle_step
from sim.cells import Config
from sim.chemistry import compile_catalog


@pytest.mark.parametrize("split", [False, True])
def test_thermal_rounding_at_healing_and_death(split):
    chem = compile_catalog()
    cfg = WorldConfig(Config(6, 6, 6), max_agents=2, physics_ticks=0)
    cold, hot = (1, 1, 1), (3, 1, 3)
    frame = environment.reset(cfg, chem, jax.random.key(1), spawn_pos=[cold, hot])
    cells = frame.cells.replace(
        temp=frame.cells.temp.at[cold].set(-63).at[hot].set(66),
        material=frame.cells.material.at[4, 1, 3].set(chem.names.index("steam")),
    )
    # At 66°C, rounded heat damage plus steam contact costs exactly one float more than 9.2f.
    lethal = np.nextafter(np.float32(9.2), np.float32(10))
    bodies = frame.bodies.replace(
        body_temp=jnp.array([17, 66], jnp.float32),
        health=jnp.array([90, lethal], jnp.float32),
    )

    def update(state):
        if split:
            b = state.bodies
            return settle_step(b, state.cells, chem, cfg.body, b.energy, b.health, jnp.zeros_like(b.energy))[0]
        idle = environment.Actions(
            jnp.zeros((2, 6), jnp.float32), jnp.zeros(2, jnp.uint8), jnp.zeros((2, 1), jnp.float32)
        )
        return environment.step(state, idle, chem, cfg).bodies

    after = jax.jit(update)(frame._replace(cells=cells, bodies=bodies))
    np.testing.assert_array_equal(after.body_temp, [5, 66])
    np.testing.assert_array_equal(after.health, [90.5, 0])
    np.testing.assert_array_equal(after.alive, [True, False])
