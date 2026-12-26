"""Tests for the heat and fire passes (ADR 0012).

Grids are the canonical 8x8x8 with interior placements, except the boundary row cases. Why each case is built as it
is:

- Diffusion mixes materials and recomputes the result from the `diffusivity` array and the scalar compile parameters.
  Storage rounds at random, so each cell must hold one of the two bfloat16 values around the exact result.
- Insulated uses a probe chemistry with every diffusivity zero, because the shipped catalog has no zero diffusivity
  material.
- Clamp fills the grid with air, whose raw pair share is above the 1/8 cap.
- Energy puts one hot water cell in air and checks `sum(cap * temp)` over the interior rows after one tick.
- Halving compares 20 ticks at tick_s 0.05 with 40 ticks at tick_s 0.025.
- Oil ignition keys come from an offline probe: seed 83 draws below the oil flammability chance at the oil cell, seed
  0 above it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _heat_fire_helpers import _cells as _cells_at_size
from _heat_fire_helpers import _expected_diffusion, _id, _interior_energy

from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.physics.heat import heat_pass
from sim import native

_store_temp = native.reference_function("physics.heat", "_store_temp")

pytestmark = pytest.mark.xdist_group("passes")


def _cells(chem, **kwargs):
    """Return canonical 8-cube cells with the given placements."""
    return _cells_at_size(chem, size=8, **kwargs)


def _step(temp: np.ndarray, toward: float) -> np.ndarray:
    """Return the next bfloat16 value in one direction for each temperature."""
    return np.nextafter(temp.astype(jnp.bfloat16), np.asarray(toward, dtype=jnp.bfloat16)).astype(np.float32)


def test_diffusion_matches_formula_across_materials(chem: Chemistry, canonical_pass_jits) -> None:
    rng = np.random.default_rng(0)
    cells = _cells(chem)
    names = [_id(chem, name) for name in ("bedrock", "rock", "soil", "wood", "metal")]
    cells = cells.replace(
        material=jnp.asarray(rng.choice(names, cells.material.shape), jnp.uint8),
        temp=jnp.asarray(rng.uniform(-50.0, 900.0, cells.temp.shape), jnp.bfloat16),
    )
    expected = np.asarray(_expected_diffusion(cells, chem))
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    stored = np.asarray(out.temp, dtype=np.float32)
    assert np.all((_step(stored, -np.inf) < expected) & (expected < _step(stored, np.inf)))
    assert np.any(np.abs(stored - np.asarray(cells.temp, dtype=np.float32)) > 1.0)


def test_stored_temperature_rounds_without_bias() -> None:
    """The mean of many stored copies matches the float32 value, and exact bfloat16 values never move."""
    for value in (20.03, 90.4, -33.1, 600.7):
        stored = np.asarray(_store_temp(jnp.full((40000,), value), jax.random.PRNGKey(1)), dtype=np.float32)
        low, high = np.unique(stored)
        assert low < value < high and high == _step(low, np.inf)
        assert stored.mean() == pytest.approx(value, abs=0.02 * float(high - low))
    exact = jnp.asarray([0.0, 20.0, 90.5, -33.0, 1000.0], jnp.float32)
    for seed in range(20):
        np.testing.assert_array_equal(_store_temp(exact, jax.random.PRNGKey(seed)).astype(jnp.float32), exact)


@pytest.mark.parametrize(("name", "start"), [("water", 90.0), ("rock", 500.0), ("metal", 900.0)])
def test_hot_solids_and_liquids_cool_in_air(chem: Chemistry, name: str, start: float) -> None:
    """A lone hot cell in air follows the float32 cooling curve, though each tick moves less than one bfloat16 step.

    Random rounding scatters single runs around the curve, so the mean of 32 runs is compared.
    """
    hot, ticks = (3, 3, 3), 3000
    cells = _cells(chem, placements={hot: name}, temps={hot: start})

    def stored_run(key):
        def body(tick, carry):
            return heat_pass(carry, chem, jax.random.fold_in(key, tick), 0)

        return jax.lax.fori_loop(0, ticks, body, cells).temp[hot].astype(jnp.float32)

    def exact_run(temp):
        return jax.lax.fori_loop(0, ticks, lambda _, t: _expected_diffusion(cells, chem, t), temp)[hot]

    exact = float(jax.jit(exact_run)(cells.temp.astype(jnp.float32)))
    assert exact < 0.85 * start
    runs = np.asarray(jax.jit(jax.vmap(stored_run))(jax.random.split(jax.random.PRNGKey(0), 32)))
    assert runs.mean() == pytest.approx(exact, rel=0.03)


def test_zero_diffusivity_keeps_interior_temperatures(chem: Chemistry) -> None:
    probe = chem.replace(diffusivity=jnp.zeros_like(chem.diffusivity))
    cells = _cells(chem, temps={(3, 3, 3): 100.0}, fill="bedrock")
    out = jax.jit(lambda c, k, ph: heat_pass(c, probe, k, ph))(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    before = np.array(cells.temp, dtype=np.float32)
    after = np.array(out.temp, dtype=np.float32)
    assert np.array_equal(after[:, 1:-1, :], before[:, 1:-1, :])


def test_phase_changes_at_thresholds(chem: Chemistry, canonical_pass_jits) -> None:
    ice, water, steam, rock = (1, 2, 2), (3, 2, 2), (2, 4, 3), (4, 4, 4)
    cells = _cells(
        chem,
        placements={ice: "ice", water: "water", steam: "steam", rock: "rock"},
        temps={ice: 10.0, water: 150.0, steam: 0.0, rock: 500.0},
        burns={ice: 5},
        ages={ice: 7},
        fill="water",
    )
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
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
    out = jax.jit(lambda c, k, ph: heat_pass(c, probe, k, ph))(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    material = np.array(out.material)
    assert material[ice_at] == _id(chem, "ice")
    assert material[ice_above] == _id(chem, "water")
    assert material[water_at] == _id(chem, "water")
    assert material[water_below] == _id(chem, "ice")


def test_phase_change_needs_a_product_and_dries_only_changed_cells(chem: Chemistry) -> None:
    """The high rule wins when both limits hold, and a limit without a product changes nothing."""
    rock, sand, soil, clay, wood = (_id(chem, name) for name in ("rock", "sand", "soil", "clay", "wood"))
    probe = chem.replace(
        diffusivity=jnp.zeros_like(chem.diffusivity),
        temp_high=chem.temp_high.at[jnp.asarray([rock, sand, soil])].set(10.0),
        temp_low=chem.temp_low.at[jnp.asarray([rock, sand, clay])].set(30.0),
        high_into=chem.high_into.at[sand].set(wood),
        low_into=chem.low_into.at[sand].set(rock).at[clay].set(rock),
    )
    placed = {(1, 2, 2): "rock", (2, 2, 2): "sand", (3, 2, 2): "soil", (4, 2, 2): "clay", (5, 2, 2): "wood"}
    cells = _cells(probe, placements=placed, burns=dict.fromkeys(placed, 3), ages=dict.fromkeys(placed, 7))
    cells = cells.replace(moisture=jnp.full_like(cells.moisture, 50))
    out = heat_pass(cells, probe, jax.random.PRNGKey(0), 0)
    row = (slice(1, 6), 2, 2)
    np.testing.assert_array_equal(out.material[row], [rock, wood, soil, rock, wood])
    np.testing.assert_array_equal(out.moisture[row], [50, 0, 50, 0, 50])
    np.testing.assert_array_equal(out.burn[row], [3, 0, 3, 0, 3])
    np.testing.assert_array_equal(out.age[row], [7, 0, 7, 0, 7])


def test_boundary_rows_hold_geo_and_sky_temperatures(chem: Chemistry, canonical_pass_jits) -> None:
    cells = _cells(chem)
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    temp = np.array(out.temp, dtype=np.float32)
    assert np.all(temp[:, 0, :] == np.float32(float(chem.geo_temp)))
    assert np.all(temp[:, -1, :] == np.float32(float(chem.sky_temp)))


def test_custom_geo_temp_sets_bottom_row() -> None:
    """A chemistry compiled with geo_temp 99 puts the bottom row at 99 degrees."""
    probe = compile_catalog(geo_temp=99.0)
    cells = _cells(probe)
    out = jax.jit(lambda c, k, ph: heat_pass(c, probe, k, ph))(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    temp = np.array(out.temp, dtype=np.float32)
    assert np.all(temp[:, 0, :] == np.float32(99.0))
    assert np.all(temp[:, -1, :] == np.float32(float(probe.sky_temp)))


def test_air_pair_share_is_clamped_to_one_eighth(chem: Chemistry, canonical_pass_jits) -> None:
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
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    result = np.array(out.temp, dtype=np.float32)
    expected_neighbor = np.array(jnp.asarray(20.0 + 80.0 / 8.0, dtype=jnp.bfloat16), dtype=np.float32)
    assert result[2, 3, 3] == expected_neighbor
    assert result[hot] == np.float32(40.0)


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
        probe = compile_catalog(tick_s=tick_s)
        cells = _cells(probe, temps={center: 100.0}, fill="water")
        heat_jit = jax.jit(lambda c, k, ph: heat_pass(c, probe, k, ph))
        for _ in range(ticks):
            cells = heat_jit(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
        return np.array(cells.temp, dtype=np.float32)

    coarse = run(0.05, 20)
    fine = run(0.025, 40)
    assert coarse[center] < 100.0
    assert coarse[2, 3, 3] > 20.0
    assert abs(float(coarse[center]) - float(fine[center])) <= 1.5
    assert abs(float(coarse[2, 3, 3]) - float(fine[2, 3, 3])) <= 1.5


def test_interior_thermal_energy_conserved_across_materials(chem: Chemistry, canonical_pass_jits) -> None:
    """One hot water cell in air keeps the interior energy and loses under 1% of its gap.

    The hot cell sits at the grid center, so in one tick only it
    and its immediate neighbors move and the boundary rows do not
    take heat. The interior sum uses the catalog density and heat
    capacity of each cell material before and after the tick.
    """
    hot = (3, 3, 3)
    cells = _cells(chem, placements={hot: "water"}, temps={hot: 100.0}, fill="air")
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    assert _interior_energy(out, chem) == pytest.approx(_interior_energy(cells, chem), rel=0.01)
    # 1% of the 80 degree gap to the air is 0.8 degrees.
    assert float(out.temp[hot]) >= 99.2
