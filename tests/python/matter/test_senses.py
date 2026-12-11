"""Tests for the compact facing patch encoder (ADR 0012, slice 7).

Grids are 8 by 8 by 8 unless a test needs room to rotate. Interior
coordinates run from 1 to 6 on the small grid. The facing test uses
a 16 by 16 by 16 grid, so every rotated patch stays inside the
interior and holds the same cells.
"""

import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Cells, Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, step_world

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
    if patch.shape[-1] > 9:
        rot = rot.at[2, 4, 4, 9].set(jnp.float32(0.0))
    return rot


def _reference_los_tables():
    """Exact rational segment-plane LOS tables, built independently here.

    For each patch cell, the center-to-center segment from the eye at
    (2, 4, 4) is walked with fractions.Fraction plane-crossing times.
    Sub-interval midpoints give the interior voxels whose open interior
    the segment traverses. An instant crossing exactly two planes gives
    one edge gate (the two flanking voxels). An instant crossing all
    three planes gives one vertex gate (the six two-step paths through
    the surrounding 2 by 2 by 2 cube). Unused slots pad with flat 202,
    the eye cell, which always reads see-through.
    """
    from fractions import Fraction
    from itertools import permutations

    eye = (2, 4, 4)
    center = (Fraction(5, 2), Fraction(9, 2), Fraction(9, 2))
    interior = np.full((729, 12), 202, dtype=np.int32)
    edge_gates = np.full((729, 4, 2), 202, dtype=np.int32)
    vtx_gates = np.full((729, 4, 6, 2), 202, dtype=np.int32)

    def flat(cell):
        return cell[0] * 81 + cell[1] * 9 + cell[2]

    for f in range(9):
        for u in range(9):
            for r in range(9):
                delta = (f - eye[0], u - eye[1], r - eye[2])
                if delta == (0, 0, 0):
                    continue
                crossings = {}
                for axis in range(3):
                    if delta[axis] == 0:
                        continue
                    lo = min(center[axis], center[axis] + delta[axis])
                    hi = max(center[axis], center[axis] + delta[axis])
                    plane = math.floor(lo) + 1
                    while plane < hi:
                        t = (Fraction(plane) - center[axis]) / delta[axis]
                        crossings.setdefault(t, set()).add(axis)
                        plane += 1
                events = sorted(crossings)
                bounds = [Fraction(0), *events, Fraction(1)]
                voxels = []
                for i in range(len(bounds) - 1):
                    mid = (bounds[i] + bounds[i + 1]) / 2
                    voxels.append(tuple(math.floor(center[c] + delta[c] * mid) for c in range(3)))
                idx = flat((f, u, r))
                mids = []
                for voxel in voxels[1:-1]:
                    if voxel not in mids:
                        mids.append(voxel)
                assert len(mids) <= 12
                for j, voxel in enumerate(mids):
                    interior[idx, j] = flat(voxel)
                edge_idx = 0
                vtx_idx = 0
                for i, t in enumerate(events):
                    pre, post = voxels[i], voxels[i + 1]
                    axes = sorted(crossings[t])
                    if len(axes) == 2:
                        flanks = []
                        for a_val in (pre[axes[0]], post[axes[0]]):
                            for b_val in (pre[axes[1]], post[axes[1]]):
                                cell = list(pre)
                                cell[axes[0]] = a_val
                                cell[axes[1]] = b_val
                                cell = tuple(cell)
                                if cell not in (pre, post):
                                    flanks.append(cell)
                        assert len(flanks) == 2 and edge_idx < 4
                        edge_gates[idx, edge_idx] = [flat(flanks[0]), flat(flanks[1])]
                        edge_idx += 1
                    elif len(axes) == 3:
                        assert vtx_idx < 4
                        for j, perm in enumerate(permutations(range(3))):
                            p1 = list(pre)
                            p1[perm[0]] = post[perm[0]]
                            p2 = list(p1)
                            p2[perm[1]] = post[perm[1]]
                            vtx_gates[idx, vtx_idx, j] = [flat(tuple(p1)), flat(tuple(p2))]
                        vtx_idx += 1
    fov = np.broadcast_to(np.arange(9)[:, None, None] >= 2, (9, 9, 9)).copy()
    touch = np.zeros((9, 9, 9), dtype=bool)
    for cell in ((2, 4, 4), (3, 4, 4), (1, 4, 4), (2, 5, 4), (2, 3, 4), (2, 4, 5), (2, 4, 3)):
        touch[cell] = True
    tables = (interior, edge_gates, vtx_gates, fov, touch)
    return tuple(jnp.asarray(table) for table in tables)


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

    interior_idx, edge_idx, vtx_idx, fov_mask, touch_mask = _reference_los_tables()

    def one(body):
        pos, facing = body[0], body[1]
        forward = FWD[facing]
        cx, cy, cz = pos[0] + 2 * forward[0], pos[1], pos[2] + 2 * forward[1]
        start = (cx + HALO - 4, cy + HALO - 4, cz + HALO - 4, 0)
        patch = jax.lax.dynamic_slice(padded, start, (PATCH_SIZE, PATCH_SIZE, PATCH_SIZE, SPATIAL_CHANNELS))
        rot = _reference_rotate(patch, facing)
        mat_padded = jnp.pad(cells.material, HALO)
        mat_patch = jax.lax.dynamic_slice(mat_padded, start[:3], (PATCH_SIZE,) * 3)[..., None].astype(jnp.int32)
        rot_mat = _reference_rotate(mat_patch, facing)[..., 0]
        valid_padded = jnp.pad(jnp.ones(cells.material.shape, dtype=jnp.bool_), HALO, constant_values=False)
        valid_patch = jax.lax.dynamic_slice(valid_padded, start[:3], (PATCH_SIZE,) * 3)
        rot_valid = _reference_rotate(valid_patch[..., None].astype(jnp.float32), facing)[..., 0] > 0.5
        see_flat = (chem.transparency[rot_mat] > 0.25).reshape(729).at[202].set(True)
        vis_int = jnp.all(see_flat[interior_idx], axis=-1)
        vis_edge = jnp.all(jnp.any(see_flat[edge_idx], axis=-1), axis=-1)
        vis_vtx = jnp.all(jnp.any(jnp.all(see_flat[vtx_idx], axis=-1), axis=-1), axis=-1)
        vis = (vis_int & vis_edge & vis_vtx).reshape(9, 9, 9) & fov_mask
        touch_or = vis | touch_mask
        ones = jnp.ones((9, 9, 9), dtype=jnp.bool_)
        ch_mask = jnp.stack([vis, vis, vis, vis, vis, touch_or, vis, ones, ones, touch_or], axis=-1)
        near = (rot * ch_mask)[1:4, 3:6, 3:6, :].reshape(27, SPATIAL_CHANNELS)
        eff = (ch_mask & rot_valid[..., None]).astype(jnp.float32)
        num = (rot * eff).reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).sum(axis=(1, 3, 5))
        den = eff.reshape(3, 3, 3, 3, 3, 3, SPATIAL_CHANNELS).sum(axis=(1, 3, 5))
        far = jnp.where(den > 0.0, num / jnp.maximum(den, 1.0), 0.0).reshape(27, SPATIAL_CHANNELS)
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


def _lv_world(chem, edits):
    """Build a 16x10x16 world with a soil floor plus {(x,y,z): name} edits."""
    cells = initial_cells(Config(16, 10, 16), chem)
    mat = np.array(cells.material)
    mat[1:-1, 1:3, 1:-1] = chem.names.index("soil")
    for (x, y, z), name in edits.items():
        mat[x, y, z] = chem.names.index(name)
    return cells.replace(material=jnp.asarray(mat, jnp.uint8))


def _lv_sense(chem, edits, bodies=None, chem_override=None):
    """Sense one agent at (8,3,8) facing +x in an edited world."""
    cells = _lv_world(chem, edits)
    if bodies is None:
        bodies = _bodies([(8, 3, 8)], facing=[0])
    return sense_all(cells, bodies, chem_override or chem, CFG)


def test_limited_vision_wall_occludes_fruit(chem: Chemistry) -> None:
    """A rock between eye and fruit hides visual channels only.

    Odor and sound set behind the rock pass through unchanged, a
    second body behind the rock loses presence, and the same body
    behind glass keeps it.
    """
    rock_wall = {(10, 3, 8): "rock", (11, 3, 8): "fruit"}
    absent = _lv_sense(chem, {(10, 3, 8): "rock"})
    occluded = _lv_sense(chem, rock_wall)
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding both wall and fruit cells
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(occluded[0][0, far_idx, ch]), np.asarray(absent[0][0, far_idx, ch]), atol=1e-6
        )
    glass_wall = _lv_sense(chem, {(10, 3, 8): "glass", (11, 3, 8): "fruit"})
    assert float(np.asarray(glass_wall[0][0, far_idx, 0])) != float(np.asarray(absent[0][0, far_idx, 0]))

    def with_signals(edits, bodies):
        """Sense with real odor and sound set in the coarse cell behind the wall."""
        cells = _lv_world(chem, edits)
        cells = cells.replace(
            odor=cells.odor.at[5, 1, 4].set(jnp.bfloat16(3.0)),
            sound=cells.sound.at[5, 1, 4].set(jnp.bfloat16(3.0)),
        )
        return np.asarray(sense_all(cells, bodies, chem, CFG)[0][0])

    one_body = _bodies([(8, 3, 8)], facing=[0])
    rock_sig = with_signals({(10, 3, 8): "rock", (11, 3, 8): "fruit"}, one_body)
    open_sig = with_signals({(11, 3, 8): "fruit"}, one_body)
    for ch in (7, 8):
        assert float(rock_sig[far_idx, ch]) != 0.0
        np.testing.assert_allclose(rock_sig[far_idx, ch], open_sig[far_idx, ch], atol=1e-6)
    two_bodies = _bodies([(8, 3, 8), (11, 3, 8)], facing=[0, 0])
    rock_pres = with_signals({(10, 3, 8): "rock"}, two_bodies)
    glass_pres = with_signals({(10, 3, 8): "glass"}, two_bodies)
    assert float(rock_pres[far_idx, 9]) == 0.0
    assert float(glass_pres[far_idx, 9]) != 0.0


def test_los_blocks_straight_ahead_blocker(chem: Chemistry) -> None:
    """Rock at delta (1,0,0) occludes the fruit at delta (2,1,0)."""
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding rock and fruit cells
    rock_only = _lv_sense(chem, {(9, 3, 8): "rock"})
    blocked = _lv_sense(chem, {(9, 3, 8): "rock", (10, 4, 8): "fruit"})
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(blocked[0][0, far_idx, ch]), np.asarray(rock_only[0][0, far_idx, ch]), atol=1e-6
        )
    visible = _lv_sense(chem, {(10, 4, 8): "fruit"})
    air_only = _lv_sense(chem, {})
    assert float(np.asarray(visible[0][0, far_idx, 0])) != float(np.asarray(air_only[0][0, far_idx, 0]))


def test_los_blocks_corner_seam_leak(chem: Chemistry) -> None:
    """Diagonal rock pair seals the corner seam; a baffle wall hides all behind it."""
    far_idx = 40  # far block (bf,bu,br)=(1,1,1) holding rocks and fruit cells
    pair = {(9, 4, 8): "rock", (9, 3, 9): "rock"}
    # Baseline seals the fruit cell with opaque rock instead of air: fruit is
    # itself opaque, so an air baseline would let pooled cells behind the
    # fruit cell show through and change the block for a second reason.
    pair_only = _lv_sense(chem, {**pair, (10, 4, 9): "rock"})
    sealed = _lv_sense(chem, {**pair, (10, 4, 9): "fruit"})
    for ch in (0, 1, 2, 3, 4, 6):
        np.testing.assert_allclose(
            np.asarray(sealed[0][0, far_idx, ch]), np.asarray(pair_only[0][0, far_idx, ch]), atol=1e-6
        )
    single_only = _lv_sense(chem, {(9, 4, 8): "rock"})
    single_open = _lv_sense(chem, {(9, 4, 8): "rock", (10, 4, 9): "fruit"})
    assert float(np.asarray(single_open[0][0, far_idx, 0])) != float(np.asarray(single_only[0][0, far_idx, 0]))
    wall = {(9, y, z): "rock" for y in range(2, 7) for z in range(4, 13)}
    fruits = {
        (10, 3, 8): "fruit",
        (10, 4, 8): "fruit",
        (10, 4, 9): "fruit",
        (10, 2, 9): "fruit",
        (11, 3, 8): "fruit",
        (11, 5, 10): "fruit",
        (11, 2, 6): "fruit",
        (12, 4, 11): "fruit",
    }
    wall_only = np.asarray(_lv_sense(chem, wall)[0][0])
    wall_fruit = np.asarray(_lv_sense(chem, {**wall, **fruits})[0][0])
    np.testing.assert_array_equal(wall_fruit, wall_only)


def _los_probe_scenes(chem: Chemistry, delta, blocker):
    """Probe one patch cell's LOS in forward and reversed scenes via light.

    Forward scene: observer at the origin facing +x, light only at the
    target cell. Reversed scene: observer at the target cell facing
    back (-x), light only at the origin cell. The single rock blocker
    sits at the same world cell in both scenes. Returns the pair of
    visibility booleans read from the light channel (near cells read
    directly; far cells read the pooled block, which is nonzero only
    when the one lit cell is visible).
    """
    origin = (7, 7, 7)
    target = tuple(origin[c] + delta[c] for c in range(3))
    edits = {}
    if blocker is not None:
        edits[tuple(origin[c] + blocker[c] for c in range(3))] = "rock"
    base = _cells(chem, edits, size=16)

    def visible(observer, facing, lit, patch_cell):
        cells = base.replace(light=base.light.at[lit].set(jnp.bfloat16(1.0)))
        spatial = np.asarray(sense_all(cells, _bodies([observer], facing=[facing]), chem, CFG)[0][0])
        f, u, r = patch_cell
        if 1 <= f <= 3 and 3 <= u <= 5 and 3 <= r <= 5:
            return float(spatial[(f - 1) * 9 + (u - 3) * 3 + (r - 3), 6]) != 0.0
        block = 27 + (f // 3) * 9 + (u // 3) * 3 + (r // 3)
        return float(spatial[block, 6]) != 0.0

    forward = visible(origin, 0, target, (2 + delta[0], 4 + delta[1], 4 + delta[2]))
    reversed_seen = visible(target, 2, origin, (2 + delta[0], 4 - delta[1], 4 + delta[2]))
    return forward, reversed_seen


def test_los_sees_floor_ahead_and_is_reversal_symmetric(chem: Chemistry) -> None:
    """Floor ahead stays visible over the stance cell; LOS reverses exactly."""
    on_floor = _lv_sense(chem, {})
    no_floor = _lv_sense(chem, {(9, 2, 8): "air", (9, 2, 9): "air", (9, 2, 7): "air"})
    for idx in (19, 20, 18):
        assert float(np.asarray(on_floor[0][0, idx, 0])) != float(np.asarray(no_floor[0][0, idx, 0]))
    mismatches = []
    for df in range(-2, 7):
        for du in range(-4, 5):
            for dr in range(-4, 5):
                delta = (df, du, dr)
                steps = max(abs(d) for d in delta)
                blocker = None
                if steps > 1:
                    blocker = tuple(
                        int(math.copysign(math.floor(abs(delta[c]) / steps + 0.5), delta[c])) if delta[c] else 0
                        for c in range(3)
                    )
                forward, reversed_seen = _los_probe_scenes(chem, delta, blocker)
                if forward != reversed_seen:
                    mismatches.append((delta, blocker))
    assert mismatches == []


def test_limited_vision_transparency_threshold_reads_chem(chem: Chemistry) -> None:
    """Visibility follows chem.transparency values, not material identity."""
    glass_id = chem.names.index("glass")
    rock_id = chem.names.index("rock")
    fruit_world = {(11, 3, 8): "fruit"}
    chem_glass_opaque = chem.replace(transparency=chem.transparency.at[glass_id].set(0.0))
    blocked = _lv_sense(chem, {(10, 3, 8): "glass", **fruit_world}, chem_override=chem_glass_opaque)
    absent = _lv_sense(chem, {(10, 3, 8): "glass"}, chem_override=chem_glass_opaque)
    np.testing.assert_allclose(np.asarray(blocked[0][0, 40, 0]), np.asarray(absent[0][0, 40, 0]), atol=1e-6)
    chem_rock_clear = chem.replace(transparency=chem.transparency.at[rock_id].set(0.9))
    through = _lv_sense(chem, {(10, 3, 8): "rock", **fruit_world}, chem_override=chem_rock_clear)
    absent_rock = _lv_sense(chem, {(10, 3, 8): "rock"}, chem_override=chem_rock_clear)
    assert float(np.asarray(through[0][0, 40, 0])) != float(np.asarray(absent_rock[0][0, 40, 0]))


def test_limited_vision_behind_and_touch(chem: Chemistry) -> None:
    """Behind cells lose visual channels; touch neighbors keep temp/presence."""
    cells = _lv_world(chem, {(7, 3, 8): "fruit", (6, 3, 8): "fruit"})
    cells = cells.replace(
        temp=cells.temp.at[7, 3, 8].set(jnp.bfloat16(60.0)),
        odor=cells.odor.at[3, 1, 4].set(jnp.bfloat16(3.0)),
    )
    bodies = _bodies([(8, 3, 8), (7, 3, 8)], facing=[0, 0])
    spatial = np.asarray(sense_all(cells, bodies, chem, CFG)[0][0])
    behind_touch = spatial[4]  # near (f,u,r)=(1,4,4): fruit df=-1
    for ch in (0, 1, 2, 3, 4, 6):
        assert behind_touch[ch] == 0.0
    assert behind_touch[5] != 0.0  # temperature stays (touch neighbor)
    assert spatial[4, 9] == 1.0  # presence of second body at touch cell (f,u,r)=(1,4,4)
    behind_far = spatial[27]  # far block (0,0,0) holds the df=-2 fruit cell
    assert behind_far[0] == 0.0 and behind_far[5] == 0.0 and behind_far[9] == 0.0
    assert spatial[31, 7] != 0.0  # odor at far block (0,1,1) is unmasked


def test_limited_vision_aim_always_visible(chem: Chemistry) -> None:
    """The aim cell reads fruit color even when ringed by opaque cells."""
    edits = {(9, 3, 8): "fruit", (9, 4, 8): "rock", (9, 2, 8): "rock", (9, 3, 7): "rock", (9, 3, 9): "rock"}
    _spatial, _scalar, aim = _lv_sense(chem, edits)
    fruit_rgb = np.asarray(chem.color[chem.names.index("fruit")], dtype=np.float32) / 255.0
    np.testing.assert_allclose(np.asarray(aim[0, :3]), fruit_rgb, atol=1e-6)


def test_senses_names_no_material(chem: Chemistry) -> None:
    """senses.py contains no quoted catalog material name."""
    source = (Path(__file__).resolve().parents[3] / "src/evolutionary_neural_networks/matter/senses.py").read_text()
    for name in chem.names:
        assert f'"{name}"' not in source
        assert f"'{name}'" not in source


class _GenomeLogitBrain:
    """A stub brain whose genome rows are the logits it emits."""

    def initialize_carry(self, key, obs):
        return jnp.zeros((), jnp.int32)

    def apply(self, genome, carry, obs):
        return BrainAction(logits=genome), carry


def _turn_world(chem, edits):
    """Return one agent at (8, 3, 8) facing +x, one physics tick, and turn genomes."""
    brain = _GenomeLogitBrain()
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=1, body=CFG)
    state = init_world(
        cfg,
        chem,
        brain,
        jax.random.PRNGKey(0),
        spawn_pos=np.asarray([(8, 3, 8)], dtype=np.int32),
        cells=_lv_world(chem, edits),
    )
    logits = np.zeros(13, dtype=np.float32)
    logits[0] = 1.0  # turn only; no move, aim, signal, or interact logits set
    genomes = jnp.asarray(np.stack([logits]))
    return cfg, brain, state, genomes


def _sense_first(state, chem):
    """Return the first body spatial sense as a numpy array."""
    return np.asarray(sense_all(state.cells, state.bodies, chem, CFG)[0][0])


def test_turn_reveals_cell_directly_behind(chem: Chemistry) -> None:
    """Fruit behind hides, then two real turn steps bring it ahead into view."""
    cfg, brain, state, genomes = _turn_world(chem, {(7, 3, 8): "fruit"})
    behind = 4  # near (f, u, r) = (1, 4, 4), the touch cell behind the eye
    before = _sense_first(state, chem)
    for ch in (0, 1, 2, 3, 4, 6):
        assert before[behind, ch] == 0.0
    for _ in range(2):
        state, _metrics = step_world(state, genomes, chem, brain, cfg)
    assert np.array_equal(np.asarray(state.bodies.pos), np.asarray([[8, 3, 8]]))
    assert int(state.bodies.facing[0]) == 2
    after = _sense_first(state, chem)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(after[NEAR_AHEAD, 0]) == pytest.approx(fruit_red, abs=1e-6)


def test_turn_toward_side_behind_cell_reveals_it(chem: Chemistry) -> None:
    """Fruit behind and to the side hides, then one turn toward it reveals it."""
    cfg, brain, state, genomes = _turn_world(chem, {(7, 3, 9): "fruit"})
    behind_side = 5  # near (f, u, r) = (1, 4, 5): one back and one right
    ahead_side = 23  # near (f, u, r) = (3, 4, 5) after one +x to +z turn
    before = _sense_first(state, chem)
    for ch in (0, 1, 2, 3, 4, 6):
        assert before[behind_side, ch] == 0.0
    state, _metrics = step_world(state, genomes, chem, brain, cfg)
    assert np.array_equal(np.asarray(state.bodies.pos), np.asarray([[8, 3, 8]]))
    assert int(state.bodies.facing[0]) == 1
    after = _sense_first(state, chem)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(after[ahead_side, 0]) == pytest.approx(fruit_red, abs=1e-6)


def test_turning_costs_only_life_cost(chem: Chemistry) -> None:
    """Two turn-only steps charge life cost twice and no move cost.

    Arithmetic: energy starts at CFG.initial_energy (100). Each step
    charges CFG.life_cost (0.25) and nothing else, so two steps leave
    100 - 2 * 0.25 = 99.5. A move cost would also charge
    CFG.move_cost (0.35) per step and leave 98.8 instead.
    """
    cfg, brain, state, genomes = _turn_world(chem, {(7, 3, 8): "fruit"})
    start = float(state.bodies.energy[0])
    assert start == pytest.approx(CFG.initial_energy, abs=1e-6)
    for _ in range(2):
        state, _metrics = step_world(state, genomes, chem, brain, cfg)
    assert np.array_equal(np.asarray(state.bodies.pos), np.asarray([[8, 3, 8]]))
    expected = start - 2 * CFG.life_cost
    assert float(state.bodies.energy[0]) == pytest.approx(expected, abs=1e-6)
    with_move = start - 2 * (CFG.life_cost + CFG.move_cost)
    assert float(state.bodies.energy[0]) != pytest.approx(with_move, abs=1e-6)
