"""Tests for the wired default passes (ADR 0012, slice 6).

The scenario is an 8 by 8 by 8 grid. The interior is mostly air,
with a rock block and a few water cells. Every cell starts at 20
degrees. No cell burns, no material emits, and no pair of placed
materials reacts, so no pass can change a material count. Water
falls and spreads by exchange, and the geothermal bottom row warms
the lowest shell to 30 degrees, but both stay far from the water
phase thresholds at 0 and 100 degrees. The test runs the default
passes eagerly and under `jax.jit`, and checks material counts,
finite fields, and bit-equal results. The jit compile of all
passes takes about two minutes on CPU. The second jit call reuses
the compiled body.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.charge import charge_pass
from evolutionary_neural_networks.matter.passes.fields import fields_pass
from evolutionary_neural_networks.matter.passes.fire import fire_pass
from evolutionary_neural_networks.matter.passes.heat import heat_pass
from evolutionary_neural_networks.matter.passes.life import life_pass
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.passes.react import react_pass
from evolutionary_neural_networks.matter.step import DEFAULT_PASSES, run_ticks

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
_FIELDS = ("material", "temp", "charge", "burn", "age", "light", "odor", "sound")


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _initial(chem: Chemistry) -> Cells:
    """Return an 8 by 8 by 8 world: air, a rock block, and water at 20 degrees."""
    cells = initial_cells(Config(8, 8, 8), chem)
    material = np.array(cells.material)
    rock = chem.names.index("rock")
    water = chem.names.index("water")
    for x in (2, 3):
        for z in (2, 3):
            material[x, 1, z] = rock
            material[x, 2, z] = rock
            material[x, 4, z] = water
    material[5, 3, 5] = water
    material[5, 2, 5] = water
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.full_like(cells.temp, 20.0),
    )


def _count(cells: Cells, chem: Chemistry, name: str) -> int:
    """Return how many cells hold the named material."""
    return int((np.array(cells.material) == chem.names.index(name)).sum())


def test_default_passes_wire(chem: Chemistry) -> None:
    """All default passes conserve counts, stay finite, and match under jit."""
    assert DEFAULT_PASSES == (move_pass, react_pass, heat_pass, fire_pass, charge_pass, life_pass, fields_pass)
    cells = _initial(chem)
    key = jax.random.PRNGKey(7)
    eager = run_ticks(cells, chem, key, 0, 8)
    for name in ("bedrock", "air", "rock", "water"):
        assert _count(eager, chem, name) == _count(cells, chem, name)
    for field in ("temp", "odor", "sound"):
        assert bool(jnp.all(jnp.isfinite(getattr(eager, field).astype(jnp.float32))))
    jit_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 8, passes=DEFAULT_PASSES))
    jit_first = jit_fn(cells, key)
    jit_second = jit_fn(cells, key)
    for field in _FIELDS:
        expected = np.array(getattr(eager, field))
        np.testing.assert_array_equal(np.array(getattr(jit_first, field)), expected)
        np.testing.assert_array_equal(np.array(getattr(jit_second, field)), expected)
