"""Tests for the heat and fire passes (ADR 0012, slice 4).

Grids are the canonical 8x8x8. Placements sit in the interior, so no case touches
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
from _heat_fire_helpers import _cells as _cells_at_size
from _heat_fire_helpers import _expected_diffusion, _id, _interior_energy

from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.passes.heat import heat_pass

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


def _cells(chem, **kwargs):
    """Return canonical 8-cube cells with the given placements."""
    return _cells_at_size(chem, size=8, **kwargs)


def test_diffusion_exact_on_bedrock_grid(chem: Chemistry, canonical_pass_jits) -> None:
    """One hot bedrock cell diffuses exactly as the formula predicts."""
    hot = (3, 3, 3)
    cells = _cells(chem, temps={hot: 100.0, (2, 2, 2): 20.0}, fill="bedrock")
    temp = np.full((8, 8, 8), 20.0, dtype=np.float32)
    temp[hot] = 100.0
    cells = cells.replace(temp=jnp.asarray(temp, dtype=jnp.bfloat16))
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    expected = _expected_diffusion(cells, chem)
    assert np.array_equal(np.array(out.temp, dtype=np.float32), expected)
    result = np.array(out.temp, dtype=np.float32)
    assert result[hot] < 100.0
    assert result[2, 3, 3] > 20.0


def test_zero_diffusivity_keeps_interior_temperatures(chem: Chemistry) -> None:
    """With every diffusivity at zero, interior temperatures do not move."""
    probe = chem.replace(diffusivity=jnp.zeros_like(chem.diffusivity))
    cells = _cells(chem, temps={(3, 3, 3): 100.0}, fill="bedrock")
    out = jax.jit(lambda c, k, ph: heat_pass(c, probe, k, ph))(cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    before = np.array(cells.temp, dtype=np.float32)
    after = np.array(out.temp, dtype=np.float32)
    assert np.array_equal(after[:, 1:-1, :], before[:, 1:-1, :])


def test_phase_changes_at_thresholds(chem: Chemistry, canonical_pass_jits) -> None:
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


def test_boundary_rows_hold_geo_and_sky_temperatures(chem: Chemistry, canonical_pass_jits) -> None:
    """The bottom row sits at the geothermal temperature and the top row at the sky temperature."""
    cells = _cells(chem)
    out = canonical_pass_jits["heat"](cells, jax.random.PRNGKey(0), jnp.asarray(0, jnp.int32))
    temp = np.array(out.temp, dtype=np.float32)
    assert np.all(temp[:, 0, :] == np.float32(float(chem.geo_temp)))
    assert np.all(temp[:, -1, :] == np.float32(float(chem.sky_temp)))


def test_custom_geo_temp_sets_bottom_row() -> None:
    """A chemistry compiled with geo_temp 99 puts the bottom row at 99 degrees."""
    probe = compile_catalog(CATALOG_DIR, geo_temp=99.0)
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
        probe = compile_catalog(CATALOG_DIR, tick_s=tick_s)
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
