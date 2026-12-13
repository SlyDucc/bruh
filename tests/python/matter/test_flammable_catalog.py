"""Tests for flammable wood, plant, and fruit in the shipped catalog (mail 137).

The grid is the smallest one, 4 by 4 by 4. One burning fire cell sits
next to one target cell in the interior. The fire cell starts with a
burn count of 255, the largest value the uint8 burn field can hold.
That setup value lets the fire source outlast the ignition window.
The fire material burns for only 20 ticks in the catalog. Wood catches
with a per-tick chance of about 0.164 at the sweep-adopted catalog
rate of brief 150, so the mean wait is about 6 ticks.

The seeds come from an offline probe. Seed 0, the first seed the probe
tried, ignites the wood cell within 400 ticks under `run_ticks` with
the fire pass only. At 400 ticks the wood cell has burned out to ash.
Seed 204 ignites the wood cell in one `fire_pass` call, because its
draw at the wood cell is below the wood per-tick chance. The same
400 tick setup with a rock target never ignites.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.fire import fire_pass
from evolutionary_neural_networks.matter.step import run_ticks

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
FIRE = (1, 1, 1)
TARGET = (2, 1, 1)
SEED_IGNITES_WITHIN_400_TICKS = 0
KEY_IGNITES_WOOD_IN_ONE_STEP = 204
TICKS = 400


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells(chem: Chemistry, target_name: str) -> Cells:
    """Return smallest-grid cells with one burning fire cell next to one target cell.

    The fire cell burn count is 255, the uint8 maximum. That setup
    value keeps the fire burning past the ignition window, because
    the catalog fire burn count is only 20 ticks.
    """
    cells = initial_cells(Config(4, 4, 4), chem)
    material = np.array(cells.material)
    burn = np.array(cells.burn)
    material[FIRE] = _id(chem, "fire")
    burn[FIRE] = 255
    material[TARGET] = _id(chem, target_name)
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        burn=jnp.asarray(burn, dtype=jnp.uint8),
    )


def test_flammable_catalog_values(chem: Chemistry) -> None:
    """Wood, plant, fruit, and seed compile to positive flammability and ash as the burn product."""
    ash = _id(chem, "ash")
    expected = {"wood": (3.582, 200), "plant": (7.164, 40), "fruit": (1.5, 20), "seed": (1.5, 10)}
    for name, (rate_per_s, burn_ticks) in expected.items():
        material = _id(chem, name)
        assert float(chem.flammability[material]) > 0.0
        assert float(chem.flammability[material]) == pytest.approx(1.0 - math.exp(-rate_per_s * 0.05), abs=1e-6)
        assert int(chem.burn_ticks[material]) == burn_ticks
        assert int(chem.burn_into[material]) == ash


@pytest.fixture(scope="module")
def fire_step(chem: Chemistry):
    """Return `fire_pass` jitted once for the 4-cube scenes, warmed in setup.

    Mail 369 round 2: the eager single step paid 55 first-touch
    compiles; one jit compile replaces them.
    """
    step = jax.jit(lambda c, k: fire_pass(c, chem, k, 0))
    step(_cells(chem, "wood"), jax.random.PRNGKey(0))
    return step


def test_wood_ignites_in_one_step_with_probed_key(chem: Chemistry, fire_step) -> None:
    """Wood next to fire ignites in one step at the probed key and keeps its full burn count."""
    cells = _cells(chem, "wood")
    out = fire_step(cells, jax.random.PRNGKey(KEY_IGNITES_WOOD_IN_ONE_STEP))
    assert np.array(out.material)[TARGET] == _id(chem, "wood")
    assert int(out.burn[TARGET]) == 200


def test_wood_catches_fire_within_400_ticks_and_rock_does_not(chem: Chemistry) -> None:
    """Wood catches from a neighboring fire cell within 400 ticks, and rock never does.

    The run uses `run_ticks` with the fire pass only, under `jax.jit`
    with a static tick count. The wood cell has either burned out to
    ash or is still wood with burn ticks left at the end.
    """
    run_400_ticks = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, TICKS, passes=(fire_pass,)))
    key = jax.random.PRNGKey(SEED_IGNITES_WITHIN_400_TICKS)

    wood_out = run_400_ticks(_cells(chem, "wood"), key)
    wood_material = int(wood_out.material[TARGET])
    assert wood_material == _id(chem, "ash") or (wood_material == _id(chem, "wood") and int(wood_out.burn[TARGET]) > 0)

    rock_out = run_400_ticks(_cells(chem, "rock"), key)
    assert int(rock_out.material[TARGET]) == _id(chem, "rock")
    assert int(rock_out.burn[TARGET]) == 0
