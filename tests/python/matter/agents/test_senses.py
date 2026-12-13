"""Tests for the compact facing patch encoder (ADR 0012, slice 7).

Grids are 8 by 8 by 8 unless a test needs room to rotate. Interior
coordinates run from 1 to 6 on the small grid. The facing test uses
a 16 by 16 by 16 grid with one fruit per call, so every rotated
patch stays inside the interior and a facing-blind encoder fails
(mail 372 item 2; a symmetric four-sided scene passed blind).
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _senses_helpers import CFG, NEAR_AHEAD, NEAR_CENTER, _bodies, _cells, _mid, _reference_sense_all

from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry

pytestmark = pytest.mark.xdist_group("passes")


@pytest.fixture(scope="module")
def sense_inv3(chem: Chemistry):
    """Return sense_all jitted with a 3-slot inventory config (non-canonical, round 3 S1)."""
    return jax.jit(lambda c, b: sense_all(c, b, chem, BodyConfig(inventory_size=3)))


@pytest.mark.slow
def test_compile_time(chem: Chemistry) -> None:
    """Jit compile plus run on an 8 grid with 4 bodies stays under 3 seconds.

    Compile-time guard in the slow tier (mail 344 section B).
    Fast sibling: test_shapes_bounds_and_dead_zero (default senses).
    """
    cells = _cells(chem)
    bodies = _bodies([(2, 2, 2), (3, 3, 3), (4, 4, 4), (2, 4, 3)], facing=[0, 1, 2, 3])
    compiled = jax.jit(lambda c, b: sense_all(c, b, chem, CFG))
    start = time.perf_counter()
    out = compiled(cells, bodies)
    jax.block_until_ready(out)
    assert time.perf_counter() - start < 3.0


def test_shapes_bounds_and_dead_zero(chem: Chemistry, canonical_pass_jits) -> None:
    """Outputs have the set shapes, stay finite, and read zero when dead."""
    cells = _cells(chem, size=8)
    bodies = _bodies([(1, 2, 2), (2, 2, 2)], alive=[True, False])
    spatial, scalar, aim = canonical_pass_jits["sense_all"](cells, bodies)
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


def test_facing_rotation_invariance(chem: Chemistry, canonical_pass_jits) -> None:
    """One object two cells ahead reads the same in every facing frame.

    One fruit per call, two cells ahead in the facing direction
    only (mail 372 item 2): a facing-blind sense_all would put the
    fruit in different patch cells per facing and fail here.
    Round 3 S1 keeps the 16-cube: on an 8-cube the 9-wide patch
    would include the shell asymmetrically per facing.
    """
    forward = ((1, 0), (0, 1), (-1, 0), (0, -1))
    spatials = []
    aims = []
    for facing in range(4):
        obj = (7 + 2 * forward[facing][0], 7, 7 + 2 * forward[facing][1])
        cells = _cells(chem, {obj: "fruit"}, size=16)
        bodies = _bodies([(7, 7, 7)], facing=[facing])
        spatial, _, aim = canonical_pass_jits["sense_all"](cells, bodies)
        spatials.append(np.array(spatial[0]))
        aims.append(np.array(aim[0]))
    for facing in range(1, 4):
        assert np.array_equal(spatials[0], spatials[facing])
        assert np.array_equal(aims[0], aims[facing])


def test_near_and_far_pooling(chem: Chemistry, canonical_pass_jits) -> None:
    """One ahead lands in the near cells; five ahead lands only in far cells."""
    bodies = _bodies([(2, 4, 4)], facing=[0])
    base, _, _ = canonical_pass_jits["sense_all"](_cells(chem), bodies)
    near_cell, _, _ = canonical_pass_jits["sense_all"](_cells(chem, {(3, 4, 4): "fruit"}), bodies)
    fruit_red = float(chem.color[_mid(chem, "fruit"), 0]) / 255.0
    assert float(near_cell[0, NEAR_AHEAD, 0]) == pytest.approx(fruit_red, abs=1e-6)
    assert not np.array_equal(np.array(base[0, :27]), np.array(near_cell[0, :27]))
    far_cell, _, _ = canonical_pass_jits["sense_all"](_cells(chem, {(7, 4, 4): "fruit"}), bodies)
    assert np.array_equal(np.array(base[0, :27]), np.array(far_cell[0, :27]))
    assert not np.array_equal(np.array(base[0, 27:]), np.array(far_cell[0, 27:]))
    assert float(far_cell[0, 27 + NEAR_AHEAD, 0]) != float(base[0, 27 + NEAR_AHEAD, 0])


def test_own_body_masking(chem: Chemistry, canonical_pass_jits) -> None:
    """Own presence reads zero at center; a body ahead reads one."""
    bodies = _bodies([(3, 4, 4), (4, 4, 4)], facing=[0, 0])
    spatial, _, aim = canonical_pass_jits["sense_all"](_cells(chem), bodies)
    assert float(spatial[0, NEAR_CENTER, 9]) == 0.0
    assert float(spatial[0, NEAR_AHEAD, 9]) == 1.0
    assert float(aim[0, 9]) == 1.0
    assert float(spatial[1, NEAR_CENTER, 9]) == 0.0


def test_inventory_scalar(chem: Chemistry, canonical_pass_jits) -> None:
    """A carried item sets the has flag and the carried property values."""
    fruit = _mid(chem, "fruit")
    cells = _cells(chem)
    carrying = _bodies([(3, 4, 4)], inv=[(fruit, 25.0, True)])
    empty = _bodies([(3, 4, 4)])
    _, scalar_carry, _ = canonical_pass_jits["sense_all"](cells, carrying)
    _, scalar_empty, _ = canonical_pass_jits["sense_all"](cells, empty)
    assert float(scalar_carry[0, 8]) == 1.0
    assert float(scalar_empty[0, 8]) == 0.0
    assert bool(jnp.all(scalar_empty[0, 9:15] == 0.0))
    assert not np.array_equal(np.array(scalar_carry[0, 8:15]), np.array(scalar_empty[0, 8:15]))
    fruit_red = float(chem.color[fruit, 0]) / 255.0
    assert float(scalar_carry[0, 9]) == pytest.approx(fruit_red, abs=1e-6)


def test_scalar_fill_frac_and_top_slot_carried(chem: Chemistry, sense_inv3) -> None:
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
    _spatial, scalar, _aim = sense_inv3(cells, bodies)
    assert float(scalar[0, 8]) == pytest.approx(2.0 / 3.0)
    seed_id = _mid(chem, "seed")
    expected = np.concatenate(
        [
            np.asarray(chem.color[seed_id], dtype=np.float32) / 255.0,
            [float(chem.state[seed_id]) / 3.0, np.log1p(float(chem.density[seed_id])) * 0.1, np.tanh(0.1)],
        ]
    )
    np.testing.assert_allclose(np.asarray(scalar[0, 9:15]), expected, atol=1e-5)


def test_slice_first_matches_reference(chem: Chemistry, canonical_pass_jits) -> None:
    """Slice-first sense_all matches the frozen grid reference within 1e-5."""
    rng = np.random.default_rng(1234)
    grid = Config(8, 8, 8)  # mail 369 round 2: was 16x12x16; parity is self-consistent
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
    positions = [(1, 1, 1), (6, 6, 6), (1, 6, 3), (6, 1, 2), (3, 3, 3), (2, 2, 6), (6, 5, 1), (4, 2, 4)]
    bodies = _bodies(
        positions,
        facing=[0, 1, 2, 3, 0, 2, 1, 3],
        alive=[True, True, True, True, True, True, True, False],
        inv=[None, (3, 25.0, True)] + [None] * 6,
    )
    got = canonical_pass_jits["sense_all"](cells, bodies)
    want = jax.jit(lambda c, b: _reference_sense_all(c, b, chem, CFG))(cells, bodies)
    for got_part, want_part in zip(got, want, strict=True):
        np.testing.assert_allclose(np.asarray(got_part), np.asarray(want_part), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(got[0][-1]), np.zeros_like(np.asarray(got[0][-1])))
