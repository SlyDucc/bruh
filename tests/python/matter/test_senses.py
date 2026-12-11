"""Tests for the compact facing patch encoder (ADR 0012, slice 7).

Grids are 8 by 8 by 8 unless a test needs room to rotate. Interior
coordinates run from 1 to 6 on the small grid. The facing test uses
a 16 by 16 by 16 grid, so every rotated patch stays inside the
interior and holds the same cells.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.senses import sense_all

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
CFG = BodyConfig()
NEAR_CENTER = 13
NEAR_AHEAD = 22


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _mid(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


def _cells(chem, placements=None, size=8) -> Cells:
    """Return initial cells with named materials placed by coordinate."""
    cells = initial_cells(Config(size, size, size), chem)
    material = np.array(cells.material)
    for coord, name in (placements or {}).items():
        material[coord] = _mid(chem, name)
    return cells.replace(material=jnp.asarray(material, dtype=jnp.uint8))


def _bodies(positions, facing=None, alive=None, inv=None) -> Bodies:
    """Build bodies at fixed positions, with optional fields per body."""
    count = len(positions)
    bodies = Bodies(
        pos=jnp.asarray(positions, dtype=jnp.int32),
        facing=jnp.asarray(facing or [0] * count, dtype=jnp.int32),
        energy=jnp.full((count,), 100.0, dtype=jnp.float32),
        health=jnp.full((count,), 100.0, dtype=jnp.float32),
        body_temp=jnp.full((count,), 20.0, dtype=jnp.float32),
        grounded=jnp.ones((count,), dtype=jnp.bool_),
        inv_mat=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_temp=jnp.zeros((count, 1), dtype=jnp.bfloat16),
        inv_age=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_burn=jnp.zeros((count, 1), dtype=jnp.uint8),
        inv_has=jnp.zeros((count, 1), dtype=jnp.bool_),
        alive=jnp.asarray(alive or [True] * count, dtype=jnp.bool_),
    )
    for i, entry in enumerate(inv or [None] * count):
        if entry is None:
            continue
        mat, temp, has = entry
        bodies = bodies.replace(
            inv_mat=bodies.inv_mat.at[i, 0].set(jnp.uint8(mat)),
            inv_temp=bodies.inv_temp.at[i, 0].set(jnp.bfloat16(temp)),
            inv_has=bodies.inv_has.at[i, 0].set(jnp.bool_(has)),
        )
    return bodies


def test_compile_time(chem: Chemistry) -> None:
    """Jit compile plus run on an 8 grid with 4 bodies stays under 3 seconds."""
    cells = _cells(chem)
    bodies = _bodies([(2, 2, 2), (3, 3, 3), (4, 4, 4), (2, 4, 3)], facing=[0, 1, 2, 3])
    compiled = jax.jit(lambda c, b: sense_all(c, b, chem, CFG))
    start = time.perf_counter()
    out = compiled(cells, bodies)
    jax.block_until_ready(out)
    assert time.perf_counter() - start < 3.0


def test_shapes_bounds_and_dead_zero(chem: Chemistry) -> None:
    """Outputs have the set shapes, stay finite, and read zero when dead."""
    cells = _cells(chem)
    bodies = _bodies([(3, 4, 4), (4, 4, 4)], alive=[True, False])
    spatial, scalar, aim = sense_all(cells, bodies, chem, CFG)
    assert spatial.shape == (2, 54, 10)
    assert scalar.shape == (2, 16)
    assert aim.shape == (2, 10)
    for arr in (spatial, scalar, aim):
        assert arr.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(arr)))
    live = spatial[0]
    assert bool(jnp.all((live[:, 0:3] >= 0.0) & (live[:, 0:3] <= 1.0 + 1e-6)))
    assert bool(jnp.all((live[:, 3] >= 0.0) & (live[:, 3] <= 1.0 + 1e-6)))
    assert bool(jnp.all((live[:, 9] >= 0.0) & (live[:, 9] <= 1.0)))
    assert float(scalar[0, 15]) == 1.0
    assert bool(jnp.all(spatial[1] == 0.0))
    assert bool(jnp.all(scalar[1] == 0.0))
    assert bool(jnp.all(aim[1] == 0.0))


def test_facing_rotation_invariance(chem: Chemistry) -> None:
    """One object two cells ahead reads the same in every facing frame."""
    forward = ((1, 0), (0, 1), (-1, 0), (0, -1))
    spatials = []
    aims = []
    for facing in range(4):
        obj = (7 + 2 * forward[facing][0], 7, 7 + 2 * forward[facing][1])
        cells = _cells(chem, {obj: "fruit"}, size=16)
        bodies = _bodies([(7, 7, 7)], facing=[facing])
        spatial, _, aim = sense_all(cells, bodies, chem, CFG)
        spatials.append(np.array(spatial[0]))
        aims.append(np.array(aim[0]))
    for facing in range(1, 4):
        assert np.array_equal(spatials[0], spatials[facing])
        assert np.array_equal(aims[0], aims[facing])


def test_near_and_far_pooling(chem: Chemistry) -> None:
    """One ahead lands in the near cells; five ahead lands only in far cells."""
    bodies = _bodies([(2, 4, 4)], facing=[0])
    base, _, _ = sense_all(_cells(chem), bodies, chem, CFG)
    near_cell, _, _ = sense_all(_cells(chem, {(3, 4, 4): "fruit"}), bodies, chem, CFG)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(near_cell[0, NEAR_AHEAD, 0]) == pytest.approx(fruit_red, abs=1e-6)
    assert not np.array_equal(np.array(base[0, :27]), np.array(near_cell[0, :27]))
    far_cell, _, _ = sense_all(_cells(chem, {(7, 4, 4): "fruit"}), bodies, chem, CFG)
    assert np.array_equal(np.array(base[0, :27]), np.array(far_cell[0, :27]))
    assert not np.array_equal(np.array(base[0, 27:]), np.array(far_cell[0, 27:]))
    assert float(far_cell[0, 27 + NEAR_AHEAD, 0]) != float(base[0, 27 + NEAR_AHEAD, 0])


def test_own_body_masking(chem: Chemistry) -> None:
    """Own presence reads zero at center; a body ahead reads one."""
    bodies = _bodies([(3, 4, 4), (4, 4, 4)], facing=[0, 0])
    spatial, _, aim = sense_all(_cells(chem), bodies, chem, CFG)
    assert float(spatial[0, NEAR_CENTER, 9]) == 0.0
    assert float(spatial[0, NEAR_AHEAD, 9]) == 1.0
    assert float(aim[0, 9]) == 1.0
    assert float(spatial[1, NEAR_CENTER, 9]) == 0.0


def test_inventory_scalar(chem: Chemistry) -> None:
    """A carried item sets the has flag and the carried property values."""
    fruit = _mid(chem, "fruit")
    cells = _cells(chem)
    carrying = _bodies([(3, 4, 4)], inv=[(fruit, 25.0, True)])
    empty = _bodies([(3, 4, 4)])
    _, scalar_carry, _ = sense_all(cells, carrying, chem, CFG)
    _, scalar_empty, _ = sense_all(cells, empty, chem, CFG)
    assert float(scalar_carry[0, 8]) == 1.0
    assert float(scalar_empty[0, 8]) == 0.0
    assert bool(jnp.all(scalar_empty[0, 9:15] == 0.0))
    assert not np.array_equal(np.array(scalar_carry[0, 8:15]), np.array(scalar_empty[0, 8:15]))
    fruit_red = float(chem.color[fruit, 0]) / 255.0
    assert float(scalar_carry[0, 9]) == pytest.approx(fruit_red, abs=1e-6)


def test_jit_matches_eager(chem: Chemistry) -> None:
    """The jitted encoder matches the eager encoder bit for bit."""
    cells = _cells(chem, {(4, 4, 4): "fruit", (2, 3, 3): "rock"})
    bodies = _bodies([(3, 4, 4), (4, 4, 4)], facing=[0, 1], alive=[True, False])
    eager = sense_all(cells, bodies, chem, CFG)
    jitted = jax.jit(lambda c, b: sense_all(c, b, chem, CFG))(cells, bodies)
    for eager_arr, jitted_arr in zip(eager, jitted, strict=True):
        assert np.array_equal(np.array(eager_arr), np.array(jitted_arr))


def test_scalar_fill_frac_and_top_slot_carried(chem: Chemistry) -> None:
    """Scalar 8 is the fill fraction; carried properties read the top filled slot."""
    bodies = Bodies(
        pos=jnp.asarray([[2, 2, 2]], dtype=jnp.int32),
        facing=jnp.zeros((1,), dtype=jnp.int32),
        energy=jnp.full((1,), 100.0, dtype=jnp.float32),
        health=jnp.full((1,), 100.0, dtype=jnp.float32),
        body_temp=jnp.full((1,), 20.0, dtype=jnp.float32),
        grounded=jnp.ones((1,), dtype=jnp.bool_),
        inv_mat=jnp.asarray([[_mid(chem, "sand"), _mid(chem, "seed"), 0]], dtype=jnp.uint8),
        inv_temp=jnp.asarray([[20.0, 30.0, 0.0]], dtype=jnp.bfloat16),
        inv_age=jnp.zeros((1, 3), dtype=jnp.uint8),
        inv_burn=jnp.zeros((1, 3), dtype=jnp.uint8),
        inv_has=jnp.asarray([[True, True, False]]),
        alive=jnp.ones((1,), dtype=jnp.bool_),
    )
    cells = _cells(chem)
    _spatial, scalar, _aim = sense_all(cells, bodies, chem, BodyConfig(inventory_size=3))
    assert float(scalar[0, 8]) == pytest.approx(2.0 / 3.0)
    seed_id = _mid(chem, "seed")
    expected = np.concatenate(
        [
            np.asarray(chem.color[seed_id], dtype=np.float32) / 255.0,
            [float(chem.state[seed_id]) / 3.0, np.log1p(float(chem.density[seed_id])) * 0.1, np.tanh(0.1)],
        ]
    )
    np.testing.assert_allclose(np.asarray(scalar[0, 9:15]), expected, atol=1e-5)


def _reference_rotate(patch, facing):
    """Frozen copy of the pre-perf-2 patch rotation."""
    rot1 = patch.transpose(2, 1, 0, 3)[:, :, ::-1, :]
    rot2 = patch[::-1, :, ::-1, :]
    rot3 = patch.transpose(2, 1, 0, 3)[::-1, :, :, :]
    rot = jnp.where(facing == 0, patch, jnp.where(facing == 1, rot1, jnp.where(facing == 2, rot2, rot3)))
    return rot.at[2, 4, 4, 9].set(jnp.float32(0.0))


def _reference_sense_all(cells, bodies, chem, cfg):
    """Frozen pre-perf-2 sense_all: property grid, slice, rotate, pool."""
    from evolutionary_neural_networks.matter.actions import FWD
    from evolutionary_neural_networks.matter.senses import (
        HALO,
        PATCH_SIZE,
        SPATIAL_CHANNELS,
        _scalar_vector,
        build_property_grid,
    )

    padded = build_property_grid(cells, bodies, chem)
    agent = (
        bodies.pos,
        bodies.facing,
        bodies.energy,
        bodies.health,
        bodies.body_temp,
        bodies.grounded,
        bodies.inv_mat,
        bodies.inv_temp,
        bodies.inv_has,
        bodies.alive,
    )

    def one(body):
        pos, facing = body[0], body[1]
        forward = FWD[facing]
        cx, cy, cz = pos[0] + 2 * forward[0], pos[1], pos[2] + 2 * forward[1]
        start = (cx + HALO - 4, cy + HALO - 4, cz + HALO - 4, 0)
        patch = jax.lax.dynamic_slice(padded, start, (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE, SPATIAL_CHANNELS))
        rot = _reference_rotate(patch, facing)
        near = rot[1:4, 3:6, 3:6, :].reshape(27, SPATIAL_CHANNELS)
        far = rot.reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).mean(axis=(1, 3, 5)).reshape(27, SPATIAL_CHANNELS)
        spatial = jnp.concatenate([near, far], axis=0)
        scalar = _scalar_vector(body, chem, cfg)
        aim = rot[3, 4, 4, :]
        alive = body[9]
        spatial = jnp.where(alive, spatial, jnp.zeros_like(spatial))
        scalar = jnp.where(alive, scalar, jnp.zeros((16,), dtype=jnp.float32))
        aim = jnp.where(alive, aim, jnp.zeros((SPATIAL_CHANNELS,), dtype=jnp.float32))
        return spatial, scalar, aim

    return jax.vmap(one)(agent)


def test_slice_first_matches_reference(chem: Chemistry) -> None:
    """Slice-first sense_all matches the frozen grid reference within 1e-5."""
    rng = np.random.default_rng(1234)
    grid = Config(16, 12, 16)
    cells = initial_cells(grid, chem)
    material = rng.integers(0, len(chem.names), size=cells.material.shape).astype(np.uint8)
    half = cells.odor.shape
    cells = cells.replace(
        material=jnp.asarray(material),
        temp=jnp.asarray(rng.normal(20.0, 15.0, cells.temp.shape), jnp.bfloat16),
        light=jnp.asarray(rng.random(cells.light.shape), jnp.bfloat16),
        odor=jnp.asarray(rng.normal(0.0, 2.0, half), jnp.bfloat16),
        sound=jnp.asarray(rng.normal(0.0, 2.0, half), jnp.bfloat16),
    )
    positions = [(1, 1, 1), (14, 10, 14), (1, 10, 8), (14, 1, 3), (8, 6, 8), (2, 2, 13), (13, 9, 2), (7, 3, 7)]
    bodies = _bodies(
        positions,
        facing=[0, 1, 2, 3, 0, 2, 1, 3],
        alive=[True, True, True, True, True, True, True, False],
        inv=[None, (3, 25.0, True)] + [None] * 6,
    )
    got = sense_all(cells, bodies, chem, CFG)
    want = _reference_sense_all(cells, bodies, chem, CFG)
    for got_part, want_part in zip(got, want, strict=True):
        np.testing.assert_allclose(np.asarray(got_part), np.asarray(want_part), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(got[0][-1]), np.zeros_like(np.asarray(got[0][-1])))
