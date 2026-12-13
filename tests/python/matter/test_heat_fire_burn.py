"""Tests for fire burning, ignition, and water evaporation."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _heat_fire_helpers import _cells, _id, _pool_cells

from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.fire import AUTO_IGNITE_TEMP, fire_pass
from evolutionary_neural_networks.matter.passes.heat import heat_pass
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.passes.react import react_pass
from evolutionary_neural_networks.matter.step import run_tick, run_ticks

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


KEY_IGNITES_OIL = 83
KEY_THERMAL_IGNITES = 9
KEY_BLOCKS_OIL = 0


@pytest.fixture(scope="module")
def fire_jit(chem: Chemistry):
    """Return fire_pass jitted once on the 6-cube (probed keys pin this grid, round 3 S1)."""
    return jax.jit(lambda c, k, ph: fire_pass(c, chem, k, ph))


@pytest.fixture(scope="module")
def heat_fire_tick(chem: Chemistry):
    """Return one jitted heat+fire tick on the 6-cube (probed keys pin this grid)."""
    return jax.jit(lambda c, k, tick: run_tick(c, chem, k, tick, passes=(heat_pass, fire_pass)))


def test_fire_burns_down_to_burn_into(chem: Chemistry, fire_jit) -> None:
    """A fire cell counts down and becomes its burn product at zero."""
    fire = (2, 2, 2)
    # Burn count 2 (mail 369 round 2; was 20): two passes still prove the
    # countdown and the burn-out transition with identical asserts.
    cells = _cells(chem, placements={fire: "fire"}, temps={fire: 100.0}, burns={fire: 2})
    key = jax.random.PRNGKey(0)
    out = fire_jit(cells, key, jnp.asarray(0, jnp.int32))
    assert np.array(out.material)[fire] == _id(chem, "fire")
    assert int(out.burn[fire]) == 1
    for _ in range(1):
        out = fire_jit(out, key, jnp.asarray(0, jnp.int32))
    assert np.array(out.material)[fire] == _id(chem, "smoke")
    assert int(out.burn[fire]) == 0


def test_fire_heats_neighbor_by_exact_amount(chem: Chemistry, fire_jit) -> None:
    """A rock neighbor gains one burning fire cell of heat.

    The fire cell heats itself by the same amount, floored at the
    fire start temperature of 800 degrees, so a cell set at 100
    degrees lands at 800 degrees while it burns.
    """
    fire, rock = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", rock: "rock"}, temps={fire: 100.0, rock: 20.0}, burns={fire: 20})
    out = fire_jit(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    temp = np.array(out.temp, dtype=np.float32)
    gain = np.float32(float(chem.burn_heat[_id(chem, "fire")]) * float(chem.tick_s))
    assert temp[rock] == np.float32(20.0) + gain
    assert temp[fire] == np.float32(800.0)
    assert np.array(out.material)[rock] == _id(chem, "rock")
    assert int(out.burn[rock]) == 0


def test_oil_ignites_with_probed_key_and_keeps_full_burn(chem: Chemistry, fire_jit) -> None:
    """Oil next to fire ignites at the probed key and keeps its full burn count that tick."""
    fire, oil = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", oil: "oil"}, temps={fire: 100.0, oil: 20.0}, burns={fire: 5})
    out = fire_jit(cells, jax.random.PRNGKey(KEY_IGNITES_OIL), jnp.asarray(0, jnp.int32))
    assert np.array(out.material)[oil] == _id(chem, "oil")
    assert int(out.burn[oil]) == int(chem.burn_ticks[_id(chem, "oil")])
    assert int(out.burn[fire]) == 4
    expected_oil = np.float32(20.0) + np.float32(float(chem.burn_heat[_id(chem, "fire")]) * float(chem.tick_s))
    assert np.array(out.temp, dtype=np.float32)[oil] == expected_oil


def test_oil_stays_unlit_with_blocking_key(chem: Chemistry, fire_jit) -> None:
    """Oil next to fire stays unlit when the draw is above its flammability chance."""
    fire, oil = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", oil: "oil"}, temps={fire: 100.0, oil: 20.0}, burns={fire: 5})
    out = fire_jit(cells, jax.random.PRNGKey(KEY_BLOCKS_OIL), jnp.asarray(0, jnp.int32))
    assert np.array(out.material)[oil] == _id(chem, "oil")
    assert int(out.burn[oil]) == 0


def test_rock_never_ignites_next_to_fire(chem: Chemistry, fire_jit) -> None:
    """A rock cell with no burn ticks never ignites, over repeated ticks."""
    fire, rock = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", rock: "rock"}, temps={fire: 100.0, rock: 20.0}, burns={fire: 20})
    out = cells
    for seed in range(10):
        out = fire_jit(out, jax.random.PRNGKey(seed), jnp.asarray(0, jnp.int32))
    assert np.array(out.material)[rock] == _id(chem, "rock")
    assert int(out.burn[rock]) == 0


def test_run_tick_with_heat_and_fire_passes(chem: Chemistry, heat_fire_tick) -> None:
    """The step runner accepts the heat and fire passes in sequence."""
    fire = (2, 2, 2)
    cells = _cells(chem, placements={fire: "fire"}, temps={fire: 100.0}, burns={fire: 20})
    out = heat_fire_tick(cells, jax.random.PRNGKey(0), 0)
    assert int(out.burn[fire]) == 19
    assert out.material.shape == cells.material.shape
    assert out.temp.dtype == jnp.bfloat16


def test_fire_stays_hot_while_burning_and_cools_after_burnout(chem: Chemistry, heat_fire_tick) -> None:
    """A fire cell in air stays above 500 degrees while burning, then cools as smoke.

    Each tick runs heat then fire. The fire cell must stay at or
    above 600 degrees on every burning tick, and its neighbor air
    must warm above 35 degrees. After it burns out into smoke, 15
    more ticks cool the cell below 200 degrees.
    """
    fire = (3, 3, 3)
    cells = _cells(chem, placements={fire: "fire"}, temps={fire: 800.0}, burns={fire: 10}, fill="air")
    out = cells
    for tick in range(8):
        out = heat_fire_tick(out, jax.random.PRNGKey(tick), 0)
        assert float(out.temp[fire]) >= 600.0
        assert float(out.temp[fire]) > 500.0
    assert float(out.temp[2, 3, 3]) > 35.0
    for tick in range(8, 10):
        out = heat_fire_tick(out, jax.random.PRNGKey(tick), 0)
    assert np.array(out.material)[fire] == _id(chem, "smoke")
    for tick in range(10, 25):
        out = heat_fire_tick(out, jax.random.PRNGKey(tick), 0)
    assert float(out.temp[fire]) < 200.0


def test_burning_wood_heats_neighbors(chem: Chemistry, heat_fire_tick) -> None:
    """Burning wood warms itself and an adjacent water cell over 10 ticks."""
    wood, water = (3, 3, 3), (2, 3, 3)
    cells = _cells(
        chem,
        placements={wood: "wood", water: "water"},
        temps={wood: 20.0, water: 20.0},
        burns={wood: 20},
        fill="air",
    )
    out = cells
    for tick in range(10):
        out = heat_fire_tick(out, jax.random.PRNGKey(tick), 0)
    assert np.array(out.material)[wood] == _id(chem, "wood")
    assert float(out.temp[wood]) > 20.0
    assert float(out.temp[water]) > 20.0


@pytest.mark.slow
def test_fire_bakes_clay_into_brick(chem: Chemistry) -> None:
    """Clay next to a burning fire cell reaches the brick temperature and becomes brick.

    The brick reaction needs both cells at or above 500 degrees.
    Air fill insulates the clay, so the fire neighbor heating of
    20 degrees per tick builds up instead of spreading into clay
    neighbors. Keys 100 and up were probed offline: brick appears
    on tick 32, inside the 40 tick budget.
    Fast sibling: test_oil_ignites_with_probed_key_and_keeps_full_burn (default).
    """
    clay, fire = (2, 3, 3), (3, 3, 3)
    cells = _cells(
        chem,
        placements={clay: "clay", fire: "fire"},
        temps={clay: 20.0, fire: 800.0},
        burns={fire: 60},
        fill="air",
    )
    out = cells
    bake_tick = jax.jit(lambda c, k, tick: run_tick(c, chem, k, tick, passes=(react_pass, heat_pass, fire_pass)))
    max_clay_temp = 20.0
    brick_tick = None
    for tick in range(40):
        out = bake_tick(out, jax.random.PRNGKey(100 + tick), 0)
        max_clay_temp = max(max_clay_temp, float(out.temp[clay]))
        if brick_tick is None and int(out.material[clay]) == _id(chem, "brick"):
            brick_tick = tick + 1
    assert max_clay_temp >= 500.0
    assert brick_tick is not None
    assert np.array(out.material)[clay] == _id(chem, "brick")


def test_fire_pass_thermal_autoignition(chem: Chemistry, fire_jit) -> None:
    """A hot combustible cell with no burning neighbor ignites at AUTO_IGNITE_TEMP.

    Key 9 was probed offline: its draw at the wood cell falls below
    the wood flammability chance. The same key at 200 degrees, below
    the auto-ignite threshold, leaves the cell unlit.
    """
    wood = (3, 3, 3)
    assert AUTO_IGNITE_TEMP == 300.0
    hot = _cells(chem, placements={wood: "wood"}, temps={wood: 350.0})
    out = fire_jit(hot, jax.random.PRNGKey(KEY_THERMAL_IGNITES), jnp.asarray(0, jnp.int32))
    assert int(out.burn[wood]) == int(chem.burn_ticks[_id(chem, "wood")])
    cool = _cells(chem, placements={wood: "wood"}, temps={wood: 200.0})
    out_cool = fire_jit(cool, jax.random.PRNGKey(KEY_THERMAL_IGNITES), jnp.asarray(0, jnp.int32))
    assert int(out_cool.burn[wood]) == 0
    assert np.array(out_cool.material)[wood] == _id(chem, "wood")


@pytest.mark.slow
def test_water_evaporation_rises_and_condenses() -> None:
    """Warm water and air above 25 degrees make vapor that rises and condenses back.

    The probe chemistry raises only the geothermal boundary to 40
    degrees so the warm layer above the pool stays at or above the
    catalog evaporation minimum of 25 degrees. The reaction, its
    minimum, and the vapor condensation threshold are the shipped
    catalog values. Key seed 1 was probed offline on this 8 cubed
    grid: vapor first appears by tick 20 sampled every 5 ticks.
    Fast sibling: test_heat_fire.py::test_phase_changes_at_thresholds (default).
    """
    chem = compile_catalog(CATALOG_DIR, geo_temp=40.0, sky_temp=20.0)
    water_id, vapor_id = _id(chem, "water"), _id(chem, "vapor")
    cells = _pool_cells(chem, 8, 32.0)
    pool_count = int((np.array(cells.material) == water_id).sum())
    # Jitted once (round 3 S1): chunk keys/ticks traced, semantics unchanged.
    run_5_ticks = jax.jit(lambda c, k, tick: run_ticks(c, chem, k, tick, 5, passes=(move_pass, react_pass, heat_pass)))
    key = jax.random.PRNGKey(1)
    tick = 0
    vapor_seen = False
    vapor_peak_y = -1
    final_water = pool_count
    final_vapor = 0
    for _chunk in range(120):
        cells = run_5_ticks(cells, key, tick)
        tick += 5
        material = np.array(cells.material)
        final_vapor = int((material == vapor_id).sum())
        final_water = int((material == water_id).sum())
        if final_vapor > 0:
            vapor_seen = True
            vapor_peak_y = max(vapor_peak_y, int(np.nonzero(material == vapor_id)[1].max()))
        if vapor_seen and vapor_peak_y > 3 and final_vapor == 0 and final_water == pool_count:
            break
    assert vapor_seen
    assert vapor_peak_y > 3
    assert final_vapor == 0
    assert final_water == pool_count


@pytest.mark.slow
def test_no_evaporation_at_20_degrees() -> None:
    """Water and air held at 20 degrees never evaporate, below the 25 degree minimum.

    Fast sibling: test_heat_fire.py::test_phase_changes_at_thresholds (default).
    """
    chem = compile_catalog(CATALOG_DIR, geo_temp=20.0, sky_temp=20.0)
    vapor_id = _id(chem, "vapor")
    cells = _pool_cells(chem, 6, 20.0)
    # Jitted once (round 3 S1): chunk keys/ticks traced, semantics unchanged.
    run_25_ticks = jax.jit(
        lambda c, k, tick: run_ticks(c, chem, k, tick, 25, passes=(move_pass, react_pass, heat_pass))
    )
    key = jax.random.PRNGKey(0)
    for chunk in range(8):
        cells = run_25_ticks(cells, key, chunk * 25)
        assert int((np.array(cells.material) == vapor_id).sum()) == 0
