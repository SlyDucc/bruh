"""Tests for the heat and fire passes (ADR 0012, slice 4).

Grids are 6x6x6. Placements sit in the interior, so no case touches
the shell except the boundary row cases. The exact diffusion case
fills the grid with bedrock and recomputes the result from the
`diffusivity` array and the scalar compile parameters of the
chemistry. The insulated case uses a probe chemistry with every
diffusivity set to zero, because the shipped catalog has no zero
diffusivity material. The clamp case fills the grid with air,
whose raw pair share is above the 1/8 cap. The energy case puts
one hot water cell in air and checks that `sum(cap * temp)` over
the interior rows is conserved in one tick. The halving case runs
the same water grid for 20 ticks at tick_s 0.05 and for 40 ticks
at tick_s 0.025 and compares the final temperatures. The oil
ignition key was picked by an offline probe: seed 83 draws below
the oil flammability chance at the oil cell, and seed 0 draws
above it.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.fire import AUTO_IGNITE_TEMP, fire_pass
from evolutionary_neural_networks.matter.passes.heat import heat_pass
from evolutionary_neural_networks.matter.passes.move import move_pass
from evolutionary_neural_networks.matter.passes.react import react_pass
from evolutionary_neural_networks.matter.step import run_tick, run_ticks

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
KEY_IGNITES_OIL = 83
KEY_THERMAL_IGNITES = 9
KEY_BLOCKS_OIL = 0
SIZE = 6


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _id(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells(
    chem: Chemistry,
    placements: dict[tuple[int, int, int], str] | None = None,
    temps: dict[tuple[int, int, int], float] | None = None,
    burns: dict[tuple[int, int, int], int] | None = None,
    ages: dict[tuple[int, int, int], int] | None = None,
    fill: str | None = None,
) -> Cells:
    """Return initial cells with named materials, temperatures, and counters placed."""
    cells = initial_cells(Config(SIZE, SIZE, SIZE), chem)
    material = np.array(cells.material)
    if fill is not None:
        material[:] = _id(chem, fill)
    for coord, name in (placements or {}).items():
        material[coord] = _id(chem, name)
    temp = np.array(cells.temp, dtype=np.float32)
    for coord, value in (temps or {}).items():
        temp[coord] = value
    burn = np.zeros((SIZE, SIZE, SIZE), dtype=np.uint8)
    for coord, value in (burns or {}).items():
        burn[coord] = value
    cells = cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    cells = cells.replace(burn=jnp.asarray(burn, dtype=jnp.uint8))
    if ages:
        age = np.zeros((SIZE, SIZE, SIZE), dtype=np.uint8)
        for coord, value in ages.items():
            age[coord] = value
        cells = cells.replace(age=jnp.asarray(age, dtype=jnp.uint8))
    return cells


def _expected_diffusion(cells: Cells, chem: Chemistry) -> np.ndarray:
    """Recompute the heat formula from the chemistry arrays and return float temperatures."""
    temp = cells.temp.astype(jnp.float32)
    cap = chem.density[cells.material].astype(jnp.float32) * chem.heat_capacity[cells.material].astype(jnp.float32)
    conductivity = chem.diffusivity[cells.material].astype(jnp.float32) * cap
    factor = chem.heat_speedup * chem.tick_s / (chem.cell_size_m**2)
    padded_temp = jnp.pad(temp, 1, mode="edge")
    padded_conductivity = jnp.pad(conductivity, 1, mode="edge")
    padded_cap = jnp.pad(cap, 1, mode="edge")
    slices = (
        (slice(2, None), slice(1, -1), slice(1, -1)),
        (slice(None, -2), slice(1, -1), slice(1, -1)),
        (slice(1, -1), slice(2, None), slice(1, -1)),
        (slice(1, -1), slice(None, -2), slice(1, -1)),
        (slice(1, -1), slice(1, -1), slice(2, None)),
        (slice(1, -1), slice(1, -1), slice(None, -2)),
    )
    delta = jnp.zeros_like(temp)
    for neighbor in slices:
        neighbor_conductivity = padded_conductivity[neighbor]
        neighbor_cap = padded_cap[neighbor]
        k_sum = conductivity + neighbor_conductivity
        k_pair = jnp.where(
            k_sum > 0.0,
            2.0 * conductivity * neighbor_conductivity / jnp.where(k_sum > 0.0, k_sum, 1.0),
            0.0,
        )
        g_eff = jnp.minimum(k_pair * factor, 0.125 * jnp.minimum(cap, neighbor_cap))
        share = jnp.where(cap > 0.0, g_eff / jnp.where(cap > 0.0, cap, 1.0), 0.0)
        delta = delta + share * (padded_temp[neighbor] - temp)
    new_temp = temp + delta
    new_temp = new_temp.at[:, 0, :].set(chem.geo_temp)
    new_temp = new_temp.at[:, -1, :].set(chem.sky_temp)
    return np.array(new_temp.astype(jnp.bfloat16), dtype=np.float32)


def test_diffusion_exact_on_bedrock_grid(chem: Chemistry) -> None:
    """One hot bedrock cell diffuses exactly as the formula predicts."""
    hot = (3, 3, 3)
    cells = _cells(chem, temps={hot: 100.0, (2, 2, 2): 20.0}, fill="bedrock")
    temp = np.full((SIZE, SIZE, SIZE), 20.0, dtype=np.float32)
    temp[hot] = 100.0
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    out = heat_pass(cells, chem, jax.random.PRNGKey(0), 0)
    expected = _expected_diffusion(cells, chem)
    assert np.array_equal(np.array(out.temp, dtype=np.float32), expected)
    result = np.array(out.temp, dtype=np.float32)
    assert result[hot] < 100.0
    assert result[2, 3, 3] > 20.0


def test_zero_diffusivity_keeps_interior_temperatures(chem: Chemistry) -> None:
    """With every diffusivity at zero, interior temperatures do not move."""
    probe = chem.replace(diffusivity=jnp.zeros_like(chem.diffusivity))
    cells = _cells(chem, temps={(3, 3, 3): 100.0}, fill="bedrock")
    out = heat_pass(cells, probe, jax.random.PRNGKey(0), 0)
    before = np.array(cells.temp, dtype=np.float32)
    after = np.array(out.temp, dtype=np.float32)
    assert np.array_equal(after[:, 1:-1, :], before[:, 1:-1, :])


def test_phase_changes_at_thresholds(chem: Chemistry) -> None:
    """Ice melts, water boils, steam condenses, and rock stays rock."""
    ice, water, steam, rock = (1, 2, 2), (3, 2, 2), (2, 4, 3), (4, 4, 4)
    cells = _cells(
        chem,
        placements={ice: "ice", water: "water", steam: "steam", rock: "rock"},
        temps={ice: 10.0, water: 150.0, steam: 0.0, rock: 500.0},
        burns={ice: 5},
        ages={ice: 7},
        fill="water",
    )
    out = heat_pass(cells, chem, jax.random.PRNGKey(0), 0)
    material = np.array(out.material)
    assert material[ice] == _id(chem, "water")
    assert material[water] == _id(chem, "steam")
    assert material[steam] == _id(chem, "water")
    assert material[rock] == _id(chem, "rock")
    assert int(out.burn[ice]) == 0
    assert int(out.age[ice]) == 0


def test_phase_thresholds_are_strict(chem: Chemistry) -> None:
    """Cells exactly at a threshold stay, and cells just past it flip.

    Zero diffusivity holds interior temperatures exact, so each
    cell keeps the temperature set here. Ice at exactly its
    `temp_high` (0 degrees) stays ice, and ice just above melts.
    Water at exactly its `temp_low` (0 degrees) stays water, and
    water just below freezes.
    """
    probe = chem.replace(diffusivity=jnp.zeros_like(chem.diffusivity))
    ice_at, ice_above = (1, 2, 2), (2, 2, 2)
    water_at, water_below = (3, 2, 2), (4, 2, 2)
    cells = _cells(
        chem,
        placements={ice_at: "ice", ice_above: "ice", water_at: "water", water_below: "water"},
        temps={ice_at: 0.0, ice_above: 0.5, water_at: 0.0, water_below: -0.5},
    )
    out = heat_pass(cells, probe, jax.random.PRNGKey(0), 0)
    material = np.array(out.material)
    assert material[ice_at] == _id(chem, "ice")
    assert material[ice_above] == _id(chem, "water")
    assert material[water_at] == _id(chem, "water")
    assert material[water_below] == _id(chem, "ice")


def test_boundary_rows_hold_geo_and_sky_temperatures(chem: Chemistry) -> None:
    """The bottom row sits at the geothermal temperature and the top row at the sky temperature."""
    cells = _cells(chem)
    out = heat_pass(cells, chem, jax.random.PRNGKey(0), 0)
    temp = np.array(out.temp, dtype=np.float32)
    assert np.all(temp[:, 0, :] == np.float32(float(chem.geo_temp)))
    assert np.all(temp[:, -1, :] == np.float32(float(chem.sky_temp)))


def test_custom_geo_temp_sets_bottom_row() -> None:
    """A chemistry compiled with geo_temp 99 puts the bottom row at 99 degrees."""
    probe = compile_catalog(CATALOG_DIR, geo_temp=99.0)
    cells = _cells(probe)
    out = heat_pass(cells, probe, jax.random.PRNGKey(0), 0)
    temp = np.array(out.temp, dtype=np.float32)
    assert np.all(temp[:, 0, :] == np.float32(99.0))
    assert np.all(temp[:, -1, :] == np.float32(float(probe.sky_temp)))


def test_air_pair_share_is_clamped_to_one_eighth(chem: Chemistry) -> None:
    """Air diffuses at the clamped 1/8 share, not at its large raw share.

    The raw air pair share from the chemistry scalars is about 6.9,
    which is above the cap. With the cap, a hot air cell next to
    20 degree cells gains exactly 1/8 of the 80 degree gap per tick
    from each of its 6 neighbors, so it lands at 40 degrees and
    keeps 25% of its temperature gap.
    """
    air_diffusivity = float(chem.diffusivity[_id(chem, "air")])
    raw_share = air_diffusivity * float(chem.heat_speedup) * float(chem.tick_s) / float(chem.cell_size_m) ** 2
    assert raw_share > 1.0 / 8.0
    hot = (3, 3, 3)
    cells = _cells(chem, temps={hot: 100.0}, fill="air")
    out = heat_pass(cells, chem, jax.random.PRNGKey(0), 0)
    result = np.array(out.temp, dtype=np.float32)
    expected_neighbor = np.array(jnp.asarray(20.0 + 80.0 / 8.0, dtype=jnp.bfloat16), dtype=np.float32)
    assert result[2, 3, 3] == expected_neighbor
    assert result[hot] == np.float32(40.0)


def test_fire_burns_down_to_burn_into(chem: Chemistry) -> None:
    """A fire cell counts down and becomes its burn product at zero."""
    fire = (2, 2, 2)
    cells = _cells(chem, placements={fire: "fire"}, temps={fire: 100.0}, burns={fire: 20})
    key = jax.random.PRNGKey(0)
    out = fire_pass(cells, chem, key, 0)
    assert np.array(out.material)[fire] == _id(chem, "fire")
    assert int(out.burn[fire]) == 19
    for _ in range(19):
        out = fire_pass(out, chem, key, 0)
    assert np.array(out.material)[fire] == _id(chem, "smoke")
    assert int(out.burn[fire]) == 0


def test_fire_heats_neighbor_by_exact_amount(chem: Chemistry) -> None:
    """A rock neighbor gains one burning fire cell of heat.

    The fire cell heats itself by the same amount, floored at the
    fire start temperature of 800 degrees, so a cell set at 100
    degrees lands at 800 degrees while it burns.
    """
    fire, rock = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", rock: "rock"}, temps={fire: 100.0, rock: 20.0}, burns={fire: 20})
    out = fire_pass(cells, chem, jax.random.PRNGKey(0), 0)
    temp = np.array(out.temp, dtype=np.float32)
    gain = np.float32(float(chem.burn_heat[_id(chem, "fire")]) * float(chem.tick_s))
    assert temp[rock] == np.float32(20.0) + gain
    assert temp[fire] == np.float32(800.0)
    assert np.array(out.material)[rock] == _id(chem, "rock")
    assert int(out.burn[rock]) == 0


def test_oil_ignites_with_probed_key_and_keeps_full_burn(chem: Chemistry) -> None:
    """Oil next to fire ignites at the probed key and keeps its full burn count that tick."""
    fire, oil = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", oil: "oil"}, temps={fire: 100.0, oil: 20.0}, burns={fire: 5})
    out = fire_pass(cells, chem, jax.random.PRNGKey(KEY_IGNITES_OIL), 0)
    assert np.array(out.material)[oil] == _id(chem, "oil")
    assert int(out.burn[oil]) == int(chem.burn_ticks[_id(chem, "oil")])
    assert int(out.burn[fire]) == 4
    expected_oil = np.float32(20.0) + np.float32(float(chem.burn_heat[_id(chem, "fire")]) * float(chem.tick_s))
    assert np.array(out.temp, dtype=np.float32)[oil] == expected_oil


def test_oil_stays_unlit_with_blocking_key(chem: Chemistry) -> None:
    """Oil next to fire stays unlit when the draw is above its flammability chance."""
    fire, oil = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", oil: "oil"}, temps={fire: 100.0, oil: 20.0}, burns={fire: 5})
    out = fire_pass(cells, chem, jax.random.PRNGKey(KEY_BLOCKS_OIL), 0)
    assert np.array(out.material)[oil] == _id(chem, "oil")
    assert int(out.burn[oil]) == 0


def test_rock_never_ignites_next_to_fire(chem: Chemistry) -> None:
    """A rock cell with no burn ticks never ignites, over repeated ticks."""
    fire, rock = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", rock: "rock"}, temps={fire: 100.0, rock: 20.0}, burns={fire: 20})
    out = cells
    for seed in range(10):
        out = fire_pass(out, chem, jax.random.PRNGKey(seed), 0)
    assert np.array(out.material)[rock] == _id(chem, "rock")
    assert int(out.burn[rock]) == 0


def test_fire_pass_is_deterministic_for_a_fixed_key(chem: Chemistry) -> None:
    """The same cells and key give bit-equal material, temperature, and burn fields."""
    fire, oil = (2, 2, 2), (3, 2, 2)
    cells = _cells(chem, placements={fire: "fire", oil: "oil"}, temps={fire: 100.0, oil: 20.0}, burns={fire: 5})
    key = jax.random.PRNGKey(KEY_IGNITES_OIL)
    first = fire_pass(cells, chem, key, 0)
    second = fire_pass(cells, chem, key, 0)
    assert np.array_equal(np.array(first.material), np.array(second.material))
    assert np.array_equal(np.array(first.temp), np.array(second.temp))
    assert np.array_equal(np.array(first.burn), np.array(second.burn))


def test_run_tick_with_heat_and_fire_passes(chem: Chemistry) -> None:
    """The step runner accepts the heat and fire passes in sequence."""
    fire = (2, 2, 2)
    cells = _cells(chem, placements={fire: "fire"}, temps={fire: 100.0}, burns={fire: 20})
    out = run_tick(cells, chem, jax.random.PRNGKey(0), 0, passes=(heat_pass, fire_pass))
    assert int(out.burn[fire]) == 19
    assert out.material.shape == cells.material.shape
    assert out.temp.dtype == jnp.bfloat16


def test_heat_agrees_when_tick_is_halved() -> None:
    """Twenty ticks at tick_s 0.05 and forty at tick_s 0.025 end at close temperatures.

    Both runs cover the same simulated time. The explicit step
    halves its share per tick when tick_s halves, so the coarse
    and fine runs agree to within 1.5 degrees at the hot cell and
    at a neighbor. The probe for this case agreed exactly after
    the bfloat16 rounding.
    """
    center = (3, 3, 3)

    def run(tick_s: float, ticks: int) -> np.ndarray:
        probe = compile_catalog(CATALOG_DIR, tick_s=tick_s)
        cells = _cells(probe, temps={center: 100.0}, fill="water")
        for _ in range(ticks):
            cells = heat_pass(cells, probe, jax.random.PRNGKey(0), 0)
        return np.array(cells.temp, dtype=np.float32)

    coarse = run(0.05, 20)
    fine = run(0.025, 40)
    assert coarse[center] < 100.0
    assert coarse[2, 3, 3] > 20.0
    assert abs(float(coarse[center]) - float(fine[center])) <= 1.5
    assert abs(float(coarse[2, 3, 3]) - float(fine[2, 3, 3])) <= 1.5


def _interior_energy(cells: Cells, chem: Chemistry) -> float:
    """Return `sum(cap * temp)` over the rows away from the boundary rows."""
    cap = chem.density[cells.material] * chem.heat_capacity[cells.material]
    energy = (cap.astype(jnp.float32) * cells.temp.astype(jnp.float32))[:, 1:-1, :]
    return float(jnp.sum(energy))


def test_interior_thermal_energy_conserved_across_materials(chem: Chemistry) -> None:
    """One hot water cell in air keeps the interior energy and loses under 1% of its gap.

    The hot cell sits at the grid center, so in one tick only it
    and its immediate neighbors move and the boundary rows do not
    take heat. The interior sum uses the catalog density and heat
    capacity of each cell material before and after the tick.
    """
    hot = (3, 3, 3)
    cells = _cells(chem, placements={hot: "water"}, temps={hot: 100.0}, fill="air")
    out = heat_pass(cells, chem, jax.random.PRNGKey(0), 0)
    assert _interior_energy(out, chem) == pytest.approx(_interior_energy(cells, chem), rel=0.01)
    # 1% of the 80 degree gap to the air is 0.8 degrees.
    assert float(out.temp[hot]) >= 99.2


def test_fire_stays_hot_while_burning_and_cools_after_burnout(chem: Chemistry) -> None:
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
        out = run_tick(out, chem, jax.random.PRNGKey(tick), 0, passes=(heat_pass, fire_pass))
        assert float(out.temp[fire]) >= 600.0
        assert float(out.temp[fire]) > 500.0
    assert float(out.temp[2, 3, 3]) > 35.0
    for tick in range(8, 10):
        out = run_tick(out, chem, jax.random.PRNGKey(tick), 0, passes=(heat_pass, fire_pass))
    assert np.array(out.material)[fire] == _id(chem, "smoke")
    for tick in range(10, 25):
        out = run_tick(out, chem, jax.random.PRNGKey(tick), 0, passes=(heat_pass, fire_pass))
    assert float(out.temp[fire]) < 200.0


def test_burning_wood_heats_neighbors(chem: Chemistry) -> None:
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
        out = run_tick(out, chem, jax.random.PRNGKey(tick), 0, passes=(heat_pass, fire_pass))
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
    max_clay_temp = 20.0
    brick_tick = None
    for tick in range(40):
        out = run_tick(out, chem, jax.random.PRNGKey(100 + tick), 0, passes=(react_pass, heat_pass, fire_pass))
        max_clay_temp = max(max_clay_temp, float(out.temp[clay]))
        if brick_tick is None and int(out.material[clay]) == _id(chem, "brick"):
            brick_tick = tick + 1
    assert max_clay_temp >= 500.0
    assert brick_tick is not None
    assert np.array(out.material)[clay] == _id(chem, "brick")


def test_fire_pass_thermal_autoignition(chem: Chemistry) -> None:
    """A hot combustible cell with no burning neighbor ignites at AUTO_IGNITE_TEMP.

    Key 9 was probed offline: its draw at the wood cell falls below
    the wood flammability chance. The same key at 200 degrees, below
    the auto-ignite threshold, leaves the cell unlit.
    """
    wood = (3, 3, 3)
    assert AUTO_IGNITE_TEMP == 300.0
    hot = _cells(chem, placements={wood: "wood"}, temps={wood: 350.0})
    out = fire_pass(hot, chem, jax.random.PRNGKey(KEY_THERMAL_IGNITES), 0)
    assert int(out.burn[wood]) == int(chem.burn_ticks[_id(chem, "wood")])
    cool = _cells(chem, placements={wood: "wood"}, temps={wood: 200.0})
    out_cool = fire_pass(cool, chem, jax.random.PRNGKey(KEY_THERMAL_IGNITES), 0)
    assert int(out_cool.burn[wood]) == 0
    assert np.array(out_cool.material)[wood] == _id(chem, "wood")


def _pool_cells(chem: Chemistry, size: int, water_temp: float) -> Cells:
    """Return a 4 by 4 warm water pool at y=2 with warm air above it on an air grid."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    temp = np.array(cells.temp, dtype=np.float32)
    lo = size // 4
    for x in range(lo, lo + 4):
        for z in range(lo, lo + 4):
            material[x, 2, z] = _id(chem, "water")
            temp[x, 2, z] = water_temp
            temp[x, 3, z] = water_temp - 4.0
    return cells.replace(
        material=jnp.asarray(material, dtype=jnp.uint8),
        temp=jnp.asarray(temp, dtype=jnp.bfloat16),
    )


@pytest.mark.slow
def test_water_evaporation_rises_and_condenses() -> None:
    """Warm water and air above 25 degrees make vapor that rises and condenses back.

    The probe chemistry raises only the geothermal boundary to 40
    degrees so the warm layer above the pool stays at or above the
    catalog evaporation minimum of 25 degrees. The reaction, its
    minimum, and the vapor condensation threshold are the shipped
    catalog values. Key seed 1 was probed offline on this 8 cubed
    grid: vapor first appears by tick 20 sampled every 5 ticks.
    """
    chem = compile_catalog(CATALOG_DIR, geo_temp=40.0, sky_temp=20.0)
    water_id, vapor_id = _id(chem, "water"), _id(chem, "vapor")
    cells = _pool_cells(chem, 8, 32.0)
    pool_count = int((np.array(cells.material) == water_id).sum())
    run_5_ticks = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 5, passes=(move_pass, react_pass, heat_pass)))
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
    """Water and air held at 20 degrees never evaporate, below the 25 degree minimum."""
    chem = compile_catalog(CATALOG_DIR, geo_temp=20.0, sky_temp=20.0)
    vapor_id = _id(chem, "vapor")
    cells = _pool_cells(chem, 6, 20.0)
    run_25_ticks = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 25, passes=(move_pass, react_pass, heat_pass)))
    key = jax.random.PRNGKey(0)
    for chunk in range(8):
        cells = run_25_ticks(cells, key, chunk * 25)
        assert int((np.array(cells.material) == vapor_id).sum()) == 0
