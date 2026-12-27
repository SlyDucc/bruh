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
