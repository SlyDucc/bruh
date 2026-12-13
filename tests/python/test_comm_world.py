"""Communication-stage world tests for visibility asymmetry and glass digging."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comm_helpers import (
    _FWD_XZ,
    GRID_MIN,
    _fruit_rgb,
    _logits,
    _make_chem,
    _make_chem_c,
    _mid,
    _min_fruit_dist,
    _StubBrain,
)

from evolutionary_neural_networks.matter.actions import apply_actions
from evolutionary_neural_networks.matter.bodies import BodyConfig, is_passable
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.comm import (
    build_comm_cells,
)


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    return _make_chem()


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    return _make_chem_c(chem)


def _comm_bodies(chem_c, cells, spawn, meta):
    """Return comm bodies at spawn with meta facing through `init_world`."""
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    state = init_world(wcfg, chem_c, _StubBrain(), jax.random.PRNGKey(0), spawn_pos=spawn, cells=cells)
    bodies = state.bodies.replace(facing=jnp.asarray(meta["init_facing"], dtype=jnp.int32))
    return wcfg, bodies


def _check_one_rotation(chem_c, fruit, glass, fruit_rgb, cfg2, side, food_side) -> None:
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
    passable = np.asarray(is_passable(cells.material, chem_c))
    assert all(bool(passable[tuple(pos)]) for pos in spawn)
    _wcfg, bodies = _comm_bodies(chem_c, cells, spawn, meta)
    spatial, _scalar, _aim = sense_all(cells, bodies, chem_c, cfg2)
    control_mat = material.copy()
    control_mat[control_mat == fruit] = _mid(chem_c, "air")
    control_cells = cells.replace(material=jnp.asarray(control_mat, jnp.uint8))
    control_spatial, _cs, _ca = sense_all(control_cells, bodies, chem_c, cfg2)
    scout_gain = _min_fruit_dist(control_spatial[0], fruit_rgb) - _min_fruit_dist(spatial[0], fruit_rgb)
    assert scout_gain > 0.01
    assert not np.array_equal(np.asarray(spatial[0]), np.asarray(control_spatial[0]))
    np.testing.assert_array_equal(np.asarray(spatial[1]), np.asarray(control_spatial[1]))
    assert _min_fruit_dist(spatial[1], fruit_rgb) > 0.15
    _assert_glass_blocks_dig(chem_c, cells, spawn, meta, glass)
    _assert_listener_cannot_climb_back(chem_c, cells, spawn, meta, bodies, cfg2)


def test_comm_world_information_asymmetry_all_rotations(chem: Chemistry, chem_c: Chemistry) -> None:
    """Scout sees fruit through glass; listener sees none and cannot climb.

    Visibility is pinned relative to a raw fruit-to-air control: the
    scout sense must move toward fruit colour while the listener
    sense stays bit-identical, which holds for pooled far cells too.
    Glass digging is pinned by hardness and a real dig attempt, and
    climb-back by repeated jump-plus-forward actions from a chamber
    floor cell next to the baffle wall (y must never regain 3).
    """
    fruit = _mid(chem_c, "fruit")
    glass = _mid(chem_c, "glass")
    assert int(chem_c.max_age[fruit]) == 0
    assert float(chem_c.hardness[glass]) == pytest.approx(80.0)
    assert float(chem_c.hardness[glass]) > BodyConfig().dig_strength
    assert float(chem.hardness[glass]) == pytest.approx(30.0)
    assert int(chem.max_age[fruit]) == 40
    fruit_rgb = _fruit_rgb(chem_c)
    cfg2 = BodyConfig(signal_channels=2)
    for side in range(4):
        for food_side in (0, 1):
            _check_one_rotation(chem_c, fruit, glass, fruit_rgb, cfg2, side, food_side)


def _assert_glass_blocks_dig(chem_c, cells, spawn, meta, glass) -> None:
    """Digging at any accessible glass face leaves the glass in place."""
    material = np.asarray(cells.material)
    passable = np.asarray(is_passable(cells.material, chem_c))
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
    _wcfg, bodies0 = _comm_bodies(chem_c, cells, spawn, meta)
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
    cells2, _bodies2, expected = apply_actions(
        cells, bodies, dig, chem_c, BodyConfig(signal_channels=2), jax.random.PRNGKey(5)
    )
    assert int(cells2.material[glass_cell]) == glass
    assert float(expected[0]) == pytest.approx(BodyConfig().life_cost)


def _assert_listener_cannot_climb_back(chem_c, cells, spawn, meta, bodies0, cfg2) -> None:
    """Jump-plus-forward from a chamber floor never regains walkway height.

    The listener is placed on a food-chamber floor cell (standing
    row y = 1) beside a non-passable wall toward the walkway spawn,
    then driven with jump and forward for 12 action steps. Direct
    `apply_actions` steps are used instead of a brain rollout so the
    attempt is maximal and honest; y may bounce to 2 but never 3.
    """
    material = np.asarray(cells.material)
    passable = np.asarray(is_passable(cells.material, chem_c))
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
    for _step in range(12):
        cur_cells, cur_bodies, _exp = apply_actions(cur_cells, cur_bodies, drive, chem_c, cfg2, jax.random.PRNGKey(6))
        assert int(cur_bodies.pos[1, 1]) <= 2
    assert int(cur_bodies.pos[1, 1]) in (1, 2)
