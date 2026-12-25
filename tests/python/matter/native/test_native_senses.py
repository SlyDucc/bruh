"""The Rust senses against the JAX encoder (ADR 0037)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _native_helpers import random_cells

from evolutionary_neural_networks.matter.agents import Bodies, BodyConfig
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Config

GRID = Config(16, 12, 20)
BODIES = 16


def _crowd(rng) -> Bodies:
    """Return bodies close together, some next to and inside the outer shell, in all facings, and some dead."""
    zeros = jnp.zeros((BODIES, 1), jnp.uint8)
    pos = rng.integers((1, 1, 1), (9, 11, 9), (BODIES, 3))
    pos[:4] = (14, 1, 18), (1, 1, 1), (0, 0, 0), (GRID.size_x - 1, GRID.size_y - 1, GRID.size_z - 1)
    return Bodies(
        pos=jnp.asarray(pos, jnp.int32),
        facing=jnp.arange(BODIES) % 4,
        energy=jnp.full((BODIES,), 50.0),
        health=jnp.full((BODIES,), 80.0),
        body_temp=jnp.full((BODIES,), 25.0),
        grounded=jnp.ones((BODIES,), bool),
        inv_mat=zeros,
        inv_temp=jnp.zeros((BODIES, 1), jnp.bfloat16),
        inv_age=zeros,
        inv_burn=zeros,
        inv_has=jnp.zeros((BODIES, 1), bool),
        alive=jnp.arange(BODIES) % 5 != 4,
    )


def _open_world(chem, seed: int):
    """Return cells that are mostly air, so that views reach far and some cells are hidden."""
    cells = random_cells(chem, GRID, seed)
    rng = np.random.default_rng(seed)
    material = np.array(cells.material)
    clear = rng.random(material.shape) < 0.85
    clear[0], clear[-1], clear[:, 0], clear[:, -1], clear[:, :, 0], clear[:, :, -1] = (False,) * 6
    material[clear] = chem.names.index("air")
    return cells.replace(material=jnp.asarray(material))


@pytest.mark.parametrize("cfg", [BodyConfig(), BodyConfig(vision_rays=True, vision_range=14, signal_channels=2)])
def test_senses_match_jax(chem, cfg) -> None:
    worlds = [_open_world(chem, 1), random_cells(chem, GRID, 2)]
    crowds = [_crowd(np.random.default_rng(seed)) for seed in range(2)]
    if cfg.signal_channels:
        signal = jnp.asarray(np.random.default_rng(0).random((BODIES, 2)), jnp.float32)
        crowds = [crowd.replace(signal=signal) for crowd in crowds]
    cells, bodies = (jax.tree.map(lambda *leaves: jnp.stack(leaves), *batch) for batch in (worlds, crowds))

    def run(rust):
        return jax.jit(jax.vmap(lambda c, b: sense_all(c, b, chem, cfg, rust=rust)))(cells, bodies)

    for name, actual, expected in zip(("spatial", "scalar", "aim"), run(True), run(False), strict=True):
        assert np.count_nonzero(expected) > 100
        np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=0, err_msg=name)
