"""Communication-stage world tests for visibility asymmetry and glass digging."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comm_helpers import (
    _FWD_XZ,
    GRID_MIN,
    _apply_jit,
    _fruit_rgb,
    _init_world_jit,
    _logits,
    _make_chem,
    _make_chem_c,
    _mid,
    _min_fruit_dist,
    _passable_jit,
    _sense_jit,
    _StubBrain,
)

from evolutionary_neural_networks.matter.bodies import BodyConfig, is_passable
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.comm import (
    _rot_facing,
    build_comm_cells,
)
from evolutionary_neural_networks.scenarios.stage3 import _rot_point, _rotate_grid, _rotate_mask

pytestmark = pytest.mark.xdist_group("passes")


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    return _make_chem()


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    return _make_chem_c(chem)


def _comm_bodies(chem_c, cells, spawn, meta):
    """Return comm bodies at spawn with meta facing through `init_world`.

    Mail 386 item 6: the init runs under the cached
    `comm_helpers._init_world_jit` (one compile per shape) instead
    of eager `init_world` ops on the 14 by 8 by 14 grid.
    """
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    state = _init_world_jit(chem_c, wcfg, _StubBrain())(
        cells, jnp.asarray(spawn, dtype=jnp.int32), jax.random.PRNGKey(0)
    )
    bodies = state.bodies.replace(facing=jnp.asarray(meta["init_facing"], dtype=jnp.int32))
    return wcfg, bodies


def _assert_builder_layout(chem_c, fruit, side, food_side, passable_fn):
    """Build one rotation twice and pin its layout; return `(cells, spawn, meta)`.

    Pure builder checks (no bodies, senses, or actions): seeded
    rebuild is identical, meta echoes the requested rotation, masks
    are disjoint and nonempty, every fruit column sits in the food
    chamber, both spawns are passable, and the cell in front of the
    scout spawn along its init facing is glass. Rotation symmetry is a
    builder property (mail 344), so this runs for all rotations.
    """
    seed = 9100 + side * 10 + food_side
    cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=seed, side=side, food_side=food_side)
    again, again_spawn, again_meta = build_comm_cells(GRID_MIN, chem_c, seed=seed, side=side, food_side=food_side)
    material = np.asarray(cells.material)
    np.testing.assert_array_equal(material, np.asarray(again.material))
    np.testing.assert_array_equal(spawn, again_spawn)
    np.testing.assert_array_equal(meta["init_facing"], again_meta["init_facing"])
    np.testing.assert_array_equal(meta["west_mask"], again_meta["west_mask"])
    np.testing.assert_array_equal(meta["east_mask"], again_meta["east_mask"])
    assert meta["side"] == side and meta["food_side"] == food_side
    assert spawn.shape == (2, 3) and spawn.dtype == np.int32
    assert np.asarray(meta["init_facing"]).shape == (2,)
    west = np.asarray(meta["west_mask"])
    east = np.asarray(meta["east_mask"])
    assert west.shape == (GRID_MIN.size_x, GRID_MIN.size_z) and east.shape == west.shape
    assert not bool(np.any(west & east)) and int(west.sum()) > 0 and int(east.sum()) > 0
    food_mask = west if food_side == 0 else east
    other_mask = east if food_side == 0 else west
    fruit_cols = np.any(material == fruit, axis=1)
    # Columns vs columns: fruit stacks several cells per column, so
    # comparing columns in-mask against total fruit cells would fail
    # even with perfect placement (11 cols vs 35 cells at 16x10x16).
    assert int((fruit_cols & food_mask).sum()) == int(fruit_cols.sum()) >= 8
    assert int((fruit_cols & other_mask).sum()) == 0
    passable = np.asarray(passable_fn(cells.material))
    assert all(bool(passable[tuple(pos)]) for pos in spawn)
    glass = _mid(chem_c, "glass")
    scout_dx, scout_dz = _FWD_XZ[int(np.asarray(meta["init_facing"])[0])]
    scout_x, scout_y, scout_z = (int(v) for v in spawn[0])
    assert int(material[scout_x + scout_dx, scout_y, scout_z + scout_dz]) == glass
    return cells, spawn, meta


def _assert_rotation_matches_side0(chem_c, food_side) -> None:
    """Assert side `k` is side 0 rotated, same seed, for k = 1, 2, 3.

    Same seed and `food_side` keep the canonical (pre-rotation)
    layout identical, so the full material grid of side `k` must
    equal the builder's own `_rotate_grid` of side 0. That single
    equality covers the glass row, the baffle, and the shaft step
    (mail 353). Masks, spawn, and `init_facing` rotate by the same
    quarter turns through the builder's `_rotate_mask`,
    `_rot_point`, and `_rot_facing` helpers.
    """
    seed = 9100 + food_side
    base_cells, base_spawn, base_meta = build_comm_cells(GRID_MIN, chem_c, seed=seed, side=0, food_side=food_side)
    base_mat = np.asarray(base_cells.material)
    n = GRID_MIN.size_x
    for k in (1, 2, 3):
        cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=seed, side=k, food_side=food_side)
        assert meta["side"] == k and meta["food_side"] == food_side
        np.testing.assert_array_equal(np.asarray(cells.material), _rotate_grid(base_mat, k))
        np.testing.assert_array_equal(
            np.asarray(meta["west_mask"]), _rotate_mask(np.asarray(base_meta["west_mask"]), k)
        )
        np.testing.assert_array_equal(
            np.asarray(meta["east_mask"]), _rotate_mask(np.asarray(base_meta["east_mask"]), k)
        )
        want_rows = []
        for pos in base_spawn:
            rx, rz = _rot_point(int(pos[0]), int(pos[2]), k, n)
            want_rows.append([rx, int(pos[1]), rz])
        want_spawn = np.asarray(want_rows, dtype=np.int32)
        np.testing.assert_array_equal(spawn, want_spawn)
        want_facing = np.asarray(
            [_rot_facing(int(dx), int(dz), k) for dx, dz in (_FWD_XZ[int(f)] for f in base_meta["init_facing"])],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(np.asarray(meta["init_facing"]), want_facing)


def _check_one_rotation(chem_c, fruit, glass, fruit_rgb, side, food_side, sense_fn, apply_fn, passable_fn) -> None:
    """Pin one rotation: layout plus scout/listener sense asymmetry, dig, climb."""
    cells, spawn, meta = _assert_builder_layout(chem_c, fruit, side, food_side, passable_fn)
    material = np.asarray(cells.material)
    _wcfg, bodies = _comm_bodies(chem_c, cells, spawn, meta)
    spatial, _scalar, _aim = sense_fn(cells, bodies)
    control_mat = material.copy()
    control_mat[control_mat == fruit] = _mid(chem_c, "air")
    control_cells = cells.replace(material=jnp.asarray(control_mat, jnp.uint8))
    control_spatial, _cs, _ca = sense_fn(control_cells, bodies)
    scout_gain = _min_fruit_dist(control_spatial[0], fruit_rgb) - _min_fruit_dist(spatial[0], fruit_rgb)
    assert scout_gain > 0.01
    assert not np.array_equal(np.asarray(spatial[0]), np.asarray(control_spatial[0]))
    np.testing.assert_array_equal(np.asarray(spatial[1]), np.asarray(control_spatial[1]))
    assert _min_fruit_dist(spatial[1], fruit_rgb) > 0.15
    _assert_glass_blocks_dig(chem_c, cells, spawn, meta, bodies, glass, apply_fn, passable_fn)
    _assert_listener_cannot_climb_back(chem_c, cells, spawn, meta, bodies, apply_fn, passable_fn)


def _chem_pins(chem: Chemistry, chem_c: Chemistry):
    """Return `(fruit, glass)` after pinning comm chemistry constants."""
    fruit = _mid(chem_c, "fruit")
    glass = _mid(chem_c, "glass")
    assert int(chem_c.max_age[fruit]) == 0
    assert float(chem_c.hardness[glass]) == pytest.approx(80.0)
    assert float(chem_c.hardness[glass]) > BodyConfig().dig_strength
    assert float(chem.hardness[glass]) == pytest.approx(30.0)
    assert int(chem.max_age[fruit]) == 40
    return fruit, glass


def test_comm_builder_layout_all_rotations(chem_c: Chemistry) -> None:
    """Builder layout holds in every rotation, with no rollout (mail 344).

    Fast sibling of the slow all-rotations test below: rotation
    symmetry is a property of `build_comm_cells`, so all eight
    (side, food_side) layouts are pinned here without senses,
    actions, or compiles, and each side is also pinned as side 0
    rotated (same seed) for both food sides (mail 353).
    """
    fruit = _mid(chem_c, "fruit")
    passable_fn = partial(is_passable, chem=chem_c)
    for side in range(4):
        for food_side in (0, 1):
            _assert_builder_layout(chem_c, fruit, side, food_side, passable_fn)
    for food_side in (0, 1):
        _assert_rotation_matches_side0(chem_c, food_side)


def test_comm_world_information_asymmetry_one_rotation(chem: Chemistry, chem_c: Chemistry) -> None:
    """Scout sees fruit through glass; listener sees none and cannot climb.

    One rotation on the smallest grid through the cached jitted
    passes (mail 344 SHRINK). Visibility is pinned relative to a raw
    fruit-to-air control: the scout sense must move toward fruit
    colour while the listener sense stays bit-identical, which
    holds for pooled far cells too. Glass digging is pinned by
    hardness and a real dig attempt, and climb-back by repeated
    jump-plus-forward actions from a chamber floor cell next to
    the baffle wall (y must never regain 3). Mail 369 row:
    2.0 s / 19 compiles on the builder-minimum grid; the serving
    shrinks by reusing one `init_world` bodies build for the dig
    check and by 4 (not 12) climb steps, keeping the glass-front
    assert in `_assert_builder_layout`. Mail 386 round-3 row:
    1.6 s / 4 compiles; the eager `partial(is_passable, ...)` fn
    (now the cached `_passable_jit`, as in the slow sibling) and
    the jitted bodies init in `_comm_bodies` remove its remaining
    eager setup compiles. Fast siblings: the
    builder-layout test above (all rotations, layout only) and
    the slow all-rotations test below.
    """
    fruit, glass = _chem_pins(chem, chem_c)
    cfg2 = BodyConfig(signal_channels=2)
    _check_one_rotation(
        chem_c,
        fruit,
        glass,
        _fruit_rgb(chem_c),
        0,
        0,
        _sense_jit(chem_c, cfg2),
        _apply_jit(chem_c, cfg2),
        _passable_jit(chem_c),
    )


@pytest.mark.slow
def test_comm_world_information_asymmetry_all_rotations(chem: Chemistry, chem_c: Chemistry) -> None:
    """Slow tier: every rotation through the cached jitted passes (mail 344).

    Fast siblings: `test_comm_world_information_asymmetry_one_rotation`
    (one rotation) and `test_comm_builder_layout_all_rotations`
    (all rotations, builder layout only).
    """
    fruit, glass = _chem_pins(chem, chem_c)
    fruit_rgb = _fruit_rgb(chem_c)
    cfg2 = BodyConfig(signal_channels=2)
    sense_fn = _sense_jit(chem_c, cfg2)
    apply_fn = _apply_jit(chem_c, cfg2)
    passable_fn = _passable_jit(chem_c)
    for side in range(4):
        for food_side in (0, 1):
            _check_one_rotation(chem_c, fruit, glass, fruit_rgb, side, food_side, sense_fn, apply_fn, passable_fn)


def _assert_glass_blocks_dig(chem_c, cells, spawn, meta, bodies0, glass, apply_fn, passable_fn) -> None:
    """Digging at any accessible glass face leaves the glass in place."""
    material = np.asarray(cells.material)
    passable = np.asarray(passable_fn(cells.material))
    shape = material.shape
    listener_col = tuple(int(v) for v in spawn[1])
    found = None
    for gx, gy, gz in np.argwhere(material == glass):
        for facing, (dx, dz) in enumerate(_FWD_XZ):
            stand = (int(gx) - dx, int(gy), int(gz) - dz)
            if stand == listener_col:
                continue
            if not (1 <= stand[0] <= shape[0] - 2 and 1 <= stand[1] <= shape[1] - 2 and 1 <= stand[2] <= shape[2] - 2):
                continue
            if passable[stand] and not passable[(stand[0], stand[1] - 1, stand[2])]:
                found = ((int(gx), int(gy), int(gz)), stand, facing)
                break
        if found is not None:
            break
    assert found is not None, "comm world has no accessible glass face to dig"
    glass_cell, stand, facing = found
    pos = np.array(bodies0.pos)
    pos[0] = stand
    facing_arr = np.array(bodies0.facing)
    facing_arr[0] = facing
    bodies = bodies0.replace(
        pos=jnp.asarray(pos, dtype=jnp.int32),
        facing=jnp.asarray(facing_arr, dtype=jnp.int32),
        grounded=jnp.ones((2,), dtype=jnp.bool_),
    )
    dig = _logits([{11: 0.9}, {}], width=14)
    cells2, _bodies2, expected = apply_fn(cells, bodies, dig, jax.random.PRNGKey(5))
    assert int(cells2.material[glass_cell]) == glass
    assert float(expected[0]) == pytest.approx(BodyConfig().life_cost)


def _assert_listener_cannot_climb_back(chem_c, cells, spawn, meta, bodies0, apply_fn, passable_fn) -> None:
    """Jump-plus-forward from a chamber floor never regains walkway height.

    The listener is placed on a food-chamber floor cell (standing
    row y = 1) beside a non-passable wall toward the walkway spawn,
    then driven with jump and forward for 4 action steps. Direct
    `apply_actions` steps are used instead of a brain rollout so the
    attempt is maximal and honest; y may bounce to 2 but never 3.
    Four steps cover two full jump attempts: climb and jump resolve
    in a single discrete +1y step (`matter/actions.py`), so the
    former 12 steps only repeated the same attempts (mail 369 row:
    2.0 s / 19 compiles for this serving of eager applies).
    """
    material = np.asarray(cells.material)
    passable = np.asarray(passable_fn(cells.material))
    food_mask = np.asarray(meta["west_mask"] if int(meta["food_side"]) == 0 else meta["east_mask"])
    walk_x, walk_z = int(spawn[1][0]), int(spawn[1][2])
    shape = material.shape
    best = None
    for x, z in np.argwhere(food_mask):
        x, z = int(x), int(z)
        if not (passable[x, 1, z] and not passable[x, 0, z]):
            continue
        for facing, (dx, dz) in enumerate(_FWD_XZ):
            nx, nz = x + dx, z + dz
            if not (1 <= nx <= shape[0] - 2 and 1 <= nz <= shape[2] - 2):
                continue
            toward = (walk_x - x) * dx + (walk_z - z) * dz
            # Rock-ahead only: fruit columns inside the chamber are climbable
            # furniture (brief 216 pins them y=1..5 near the glass); climbing
            # one stays inside the chamber and proves nothing about the
            # baffle. The claim under test is the rock wall climb.
            if toward > 0 and int(material[nx, 1, nz]) == _mid(chem_c, "rock"):
                score = abs(walk_x - x) + abs(walk_z - z)
                if best is None or score < best[0]:
                    best = (score, (x, 1, z), facing)
    assert best is not None, "comm world has no chamber floor cell beside the baffle wall"
    _score, start, facing = best
    pos = np.array(bodies0.pos)
    pos[1] = start
    facing_arr = np.array(bodies0.facing)
    facing_arr[1] = facing
    bodies = bodies0.replace(
        pos=jnp.asarray(pos, dtype=jnp.int32),
        facing=jnp.asarray(facing_arr, dtype=jnp.int32),
        grounded=jnp.ones((2,), dtype=jnp.bool_),
    )
    drive = _logits([{}, {1: 0.9, 3: 0.9}], width=14)
    cur_cells, cur_bodies = cells, bodies
    for _step in range(4):
        cur_cells, cur_bodies, _exp = apply_fn(cur_cells, cur_bodies, drive, jax.random.PRNGKey(6))
        assert int(cur_bodies.pos[1, 1]) <= 2
    assert int(cur_bodies.pos[1, 1]) in (1, 2)
