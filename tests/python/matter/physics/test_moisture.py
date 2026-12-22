"""Tests for generic cell moisture, fire damping, RGB darkening, and closed-loop plant ecology (ADR 0029)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.agents.senses import build_property_grid, sense_all
from evolutionary_neural_networks.matter.biology.life import life_pass
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.chemistry.fire import fire_pass
from evolutionary_neural_networks.matter.physics.moisture import hydrate_cells, moisture_pass
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_ticks
from evolutionary_neural_networks.scenarios.environments.ecosystem import build_ecosystem_cells


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def _mid(chem, name: str) -> int:
    return chem.names.index(name)


def test_porous_absorption_capillary_wicking_and_impermeable_barrier(chem) -> None:
    """Porous soil wicks moisture from water up to capacity while rock stays impermeable at zero."""
    cfg = Config(10, 6, 6)
    cells = initial_cells(cfg, chem)
    mat = np.asarray(cells.material).copy()
    mat[1:9, 1, 1:5] = _mid(chem, "soil")
    mat[2, 2, 2] = _mid(chem, "water")
    mat[5, 1, 1:5] = _mid(chem, "rock")
    cells = cells.replace(material=jnp.asarray(mat, jnp.uint8))

    key = jax.random.PRNGKey(0)
    for i in range(40):
        cells = moisture_pass(cells, chem, jax.random.fold_in(key, i), 0)

    moist = np.asarray(cells.moisture, dtype=np.float32) / 255.0
    assert moist[2, 1, 2] > 0.45  # directly under water
    assert moist[3, 1, 2] > 0.20  # wicked laterally into adjacent soil
    assert moist[4, 1, 2] > 0.05  # capillary gradient extends across soil
    assert moist[5, 1, 2] == 0.0  # impermeable rock barrier stays dry
    assert moist[6, 1, 2] == 0.0  # soil behind rock barrier stays dry


def test_sand_dries_faster_than_clay_and_wet_wood_resists_fire(chem) -> None:
    """Sand evaporates faster than clay, and wet wood resists ignition while drying next to fire."""
    cfg = Config(8, 6, 6)
    cells = initial_cells(cfg, chem)
    mat = np.asarray(cells.material).copy()
    mat[2, 1, 2] = _mid(chem, "sand")
    mat[5, 1, 2] = _mid(chem, "clay")
    moist = np.zeros_like(mat)
    moist[2, 1, 2] = 90
    moist[5, 1, 2] = 90
    cells = cells.replace(material=jnp.asarray(mat, jnp.uint8), moisture=jnp.asarray(moist, jnp.uint8))

    key = jax.random.PRNGKey(1)
    for i in range(40):
        cells = moisture_pass(cells, chem, jax.random.fold_in(key, i), 0)
    assert int(cells.moisture[2, 1, 2]) < int(cells.moisture[5, 1, 2])

    # Wet wood next to fire loses moisture and resists immediate ignition.
    wcells = initial_cells(cfg, chem)
    wmat = np.asarray(wcells.material).copy()
    wburn = np.zeros_like(wmat)
    wmoist = np.zeros_like(wmat)
    wmat[3, 2, 2] = _mid(chem, "fire")
    wburn[3, 2, 2] = 20
    wmat[4, 2, 2] = _mid(chem, "wood")
    wmoist[4, 2, 2] = 100
    wcells = wcells.replace(
        material=jnp.asarray(wmat, jnp.uint8),
        burn=jnp.asarray(wburn, jnp.uint8),
        moisture=jnp.asarray(wmoist, jnp.uint8),
    )
    after = fire_pass(wcells, chem, jax.random.PRNGKey(2), 0)
    assert int(after.burn[4, 2, 2]) == 0
    assert int(after.moisture[4, 2, 2]) < 100


def test_seed_requires_light_and_moist_ground_and_rot_decays_to_air(chem) -> None:
    """Seeds sprout on sunlit damp soil, not on dry soil, shade, or open water; rot ages into air."""
    cfg = Config(10, 8, 6)
    cells = initial_cells(cfg, chem)
    mat = np.asarray(cells.material).copy()
    moist = np.zeros_like(mat)
    age = np.zeros_like(mat)
    # (2,2,2): seed on sunlit damp soil -> sprouts
    mat[2, 1, 2], mat[2, 2, 2], moist[2, 1, 2] = _mid(chem, "soil"), _mid(chem, "seed"), 120
    # (4,2,2): seed on dry soil -> does not sprout
    mat[4, 1, 2], mat[4, 2, 2] = _mid(chem, "soil"), _mid(chem, "seed")
    # (6,2,2): seed on damp soil under opaque rock roof -> shaded, does not sprout
    mat[6, 1, 2], mat[6, 2, 2], mat[6, 4, 2], moist[6, 1, 2] = (
        _mid(chem, "soil"),
        _mid(chem, "seed"),
        _mid(chem, "rock"),
        120,
    )
    # (8,2,2): seed on water -> does not sprout
    mat[8, 1, 2], mat[8, 2, 2] = _mid(chem, "water"), _mid(chem, "seed")
    # (4,2,4): seed on wet wood -> does not sprout (must root in soil)
    mat[4, 1, 4], mat[4, 2, 4], moist[4, 1, 4] = _mid(chem, "wood"), _mid(chem, "seed"), 100
    # (2,2,4): aged rot -> decays into air (not soil)
    rot_id = _mid(chem, "rot")
    mat[2, 2, 4], age[2, 2, 4] = rot_id, int(chem.max_age[rot_id]) - 1
    cells = cells.replace(
        material=jnp.asarray(mat, jnp.uint8),
        moisture=jnp.asarray(moist, jnp.uint8),
        age=jnp.asarray(age, jnp.uint8),
    )

    out = life_pass(cells, chem, jax.random.PRNGKey(0), 0)
    assert int(out.material[2, 2, 4]) == _mid(chem, "air")

    # Run several life passes so the sunlit moist seed sprouts and consumes moisture below.
    cur = cells
    for i in range(80):
        cur = life_pass(cur, chem, jax.random.fold_in(jax.random.PRNGKey(3), i), 0)
        if int(cur.material[2, 2, 2]) == _mid(chem, "plant"):
            break
    assert int(cur.material[2, 2, 2]) == _mid(chem, "plant")
    assert int(cur.moisture[2, 1, 2]) < 120
    assert int(cur.material[4, 2, 2]) != _mid(chem, "plant")
    assert int(cur.material[6, 2, 2]) != _mid(chem, "plant")
    assert int(cur.material[8, 2, 2]) != _mid(chem, "plant")
    assert int(cur.material[4, 2, 4]) != _mid(chem, "plant")


def test_moisture_darkens_sensed_rgb_without_breaking_dry_cells(chem) -> None:
    """Wet cells darken RGB in patch and ray senses while dry cells stay unchanged."""
    cfg = Config(10, 8, 10)
    dry = initial_cells(cfg, chem)
    mat = np.asarray(dry.material).copy()
    mat[1:9, 1, 1:9] = _mid(chem, "soil")
    mat[6, 2, 5] = _mid(chem, "soil")
    dry = dry.replace(material=jnp.asarray(mat, jnp.uint8))
    wet = hydrate_cells(dry, chem, steps=0, ground_saturation=1.0)

    bodies = Bodies(
        pos=jnp.asarray([[3, 2, 5]], jnp.int32),
        facing=jnp.asarray([0], jnp.int32),
        energy=jnp.full((1,), 100.0, jnp.float32),
        health=jnp.full((1,), 100.0, jnp.float32),
        body_temp=jnp.full((1,), 20.0, jnp.float32),
        grounded=jnp.ones((1,), jnp.bool_),
        inv_mat=jnp.zeros((1, 1), jnp.uint8),
        inv_temp=jnp.full((1, 1), 20.0, jnp.bfloat16),
        inv_age=jnp.zeros((1, 1), jnp.uint8),
        inv_burn=jnp.zeros((1, 1), jnp.uint8),
        inv_has=jnp.zeros((1, 1), jnp.bool_),
        alive=jnp.ones((1,), jnp.bool_),
    )
    g_dry = np.asarray(build_property_grid(dry, bodies, chem))
    g_wet = np.asarray(build_property_grid(wet, bodies, chem))
    assert np.all(g_wet[6 + 6, 2 + 6, 5 + 6, :3] < g_dry[6 + 6, 2 + 6, 5 + 6, :3])

    sp_dry, _, _ = sense_all(dry, bodies, chem, BodyConfig(vision_rays=True))
    sp_wet, _, _ = sense_all(wet, bodies, chem, BodyConfig(vision_rays=True))
    # Center ray (index 13 of far 27 rays -> slot 27 + 13 = 40) hits the soil block at (6, 2, 5).
    assert np.all(np.asarray(sp_wet[0, 40, :3]) < np.asarray(sp_dry[0, 40, :3]))


def test_ecosystem_zero_agent_closed_loop_stability(chem) -> None:
    """Over 2,000 physics ticks with zero agents, soil stays invariant, rot stays bounded, and plants persist."""
    cfg = Config(24, 14, 24)
    cells = build_ecosystem_cells(cfg, chem, seed=0)
    soil_id, plant_id, fruit_id, seed_id, rot_id = (_mid(chem, n) for n in ("soil", "plant", "fruit", "seed", "rot"))
    soil_0 = int((np.asarray(cells.material) == soil_id).sum())

    cells_end = jax.jit(lambda c: run_ticks(c, chem, jax.random.PRNGKey(0), 0, 2000, rates=DEFAULT_PASS_RATES))(cells)
    mat_end = np.asarray(cells_end.material)
    soil_end = int((mat_end == soil_id).sum())
    veg_end = int(np.isin(mat_end, [plant_id, fruit_id, seed_id]).sum())
    rot_end = int((mat_end == rot_id).sum())

    assert soil_end == soil_0
    assert veg_end > 0
    assert rot_end < (cfg.size_x - 2) * (cfg.size_z - 2) // 4


def test_hydrate_cells_matches_eager_moisture_pass_loop(chem) -> None:
    """Jitted `hydrate_cells` matches running `moisture_pass` in a Python loop bit for bit."""
    cfg = Config(10, 6, 6)
    cells = initial_cells(cfg, chem)
    mat = np.asarray(cells.material).copy()
    mat[1:9, 1, 1:5] = _mid(chem, "soil")
    mat[2, 2, 2] = _mid(chem, "water")
    cells = cells.replace(material=jnp.asarray(mat, jnp.uint8))

    fast = hydrate_cells(cells, chem, steps=12, ground_saturation=0.35, seed=7)
    ref = hydrate_cells(cells, chem, steps=0, ground_saturation=0.35, seed=7)
    key = jax.random.PRNGKey(7)
    for i in range(12):
        ref = moisture_pass(ref, chem, jax.random.fold_in(key, i), 0)
    np.testing.assert_array_equal(np.asarray(fast.moisture), np.asarray(ref.moisture))
