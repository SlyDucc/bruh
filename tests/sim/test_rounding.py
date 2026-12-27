"""Exercise the CPU replay option across import, tracing and execution."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim import native
from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog
from sim.physics.charge import charge_pass


def test_fused_oracle_preserves_small_addends_at_a_tie():
    """The exact product is halfway between consecutive binary32 values. The addend breaks the tie."""
    from _rounding_oracle import multiply_add

    for sign in (-1, 1):
        a = sign * (1.0 + 2.0**-23)
        c = np.array([-(2.0**-60), 0.0, 2.0**-60], np.float32) * sign
        expected = np.array([0x3FC00001, 0x3FC00002, 0x3FC00002], np.uint32).view(np.float32) * sign
        np.testing.assert_array_equal(multiply_add(a, 1.5, c, fused=True), expected)
        np.testing.assert_array_equal(multiply_add(a, 1.5, c, fused=False), expected[1])


def test_wet_soil_color_uses_the_same_rounding_as_physics():
    from _rounding_oracle import expect_fused, multiply_add

    from evolutionary_neural_networks.matter.world import WorldConfig, environment

    chem = compile_catalog()
    soil = chem.names.index("soil")
    cfg = WorldConfig(Config(6, 6, 6), max_agents=1, physics_ticks=0)
    state = environment.reset(cfg, chem, jax.random.key(7), spawn_pos=[(2, 1, 2)])
    target = (3, 1, 2)
    material = state.cells.material.at[target].set(soil)

    def read(water):
        cells = state.cells.replace(material=material, moisture=state.cells.moisture.at[target].set(water))
        return environment.observe(state._replace(cells=cells), chem, cfg.body).aim_features[0, :3]

    water = np.arange(256, dtype=np.uint8)
    scale = np.float32(1 / 255)
    shade = multiply_add(-0.35, water * scale, 1.0, fused=expect_fused())
    expected = shade[:, None] * (np.asarray(chem.color[soil], np.float32) * scale)
    np.testing.assert_array_equal(jax.jit(jax.vmap(read))(water), expected)


def _charge_ties(fused):
    """Check the two signs of a charge tie, including the resulting material and charge in the water."""
    chem = compile_catalog()
    cells = initial_cells(Config(4, 4, 4), chem)
    metal, water = chem.names.index("metal"), chem.names.index("water")
    pair = (slice(1, 3), 1, 1)
    material = (
        jnp.full_like(cells.material, chem.names.index("rock")).at[pair].set(jnp.array([metal, water], jnp.uint8))
    )
    cells = cells.replace(material=material)
    expected = chem.names.index("chargedmetal") if fused else metal

    def step(sign):
        charge = cells.charge.at[pair].set(jnp.array([1, -9], jnp.int8) * sign)
        return charge_pass(cells.replace(charge=charge), chem, jax.random.key(1), 0)

    run = jax.jit(jax.vmap(step))
    signs = jnp.array([-1, 1], jnp.int8)
    assert "@sim_ticks" in run.lower(signs).as_text()
    for disable in (False, True):
        with jax.disable_jit(disable):
            assert native.replay_settings()["multiply_add"] == ("fused" if fused else "separate")
            result = run(signs)
            np.testing.assert_array_equal(result.material[:, 1:3, 1, 1], [[expected, water]] * 2)
            np.testing.assert_array_equal(result.charge[:, 1:3, 1, 1], [[0, 8], [0, -8]])


@pytest.mark.parametrize("mode", [None, "separate", "fused", "typo"])
def test_cpu_replay_in_a_fresh_process(mode):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    if mode is None:
        env.pop("SIM_CPU_ROUNDING", None)
    else:
        env["SIM_CPU_ROUNDING"] = mode
    result = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True)
    if mode == "typo":
        assert result.returncode != 0 and "ValueError: SIM_CPU_ROUNDING" in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    fused = os.environ.get("SIM_CPU_ROUNDING") == "fused"
    # Changing the environment after importing Sim cannot change the policy behind a traced function.
    os.environ["SIM_CPU_ROUNDING"] = "separate" if fused else "fused"
    _charge_ties(fused)
