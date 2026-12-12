"""Tests for contested body actions, inventory stacks, and the perf3 golden."""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import (
    DIG,
    EAT,
    NONE,
    PICK_UP,
    PLACE,
    _assert_bodies_equal,
    _assert_cells_equal,
    _bodies,
    _bodies_c3,
    _cells,
    _count,
    _effects,
    _logits,
    _mat,
    _mid,
    _pos,
    _race_bodies,
    _race_cells,
    _run,
    _run_cfg,
)

from evolutionary_neural_networks.matter.actions import apply_actions
from evolutionary_neural_networks.matter.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def test_race_same_move_target(chem: Chemistry) -> None:
    """Two bodies moving into one cell: exactly one enters, fairly."""
    winners = set()
    for seed in range(10):
        cells = _race_cells(chem, "air")
        bodies = _race_bodies()
        logits = _logits([{"move_forward": 1.0}] * 2, [NONE, NONE])
        _, bodies, _ = _run(cells, bodies, logits, chem, seed=seed)
        spots = [_pos(bodies, 0), _pos(bodies, 1)]
        assert spots[0] != spots[1]
        assert sum(spot == (3, 2, 3) for spot in spots) == 1
        winners.add(0 if spots[0] == (3, 2, 3) else 1)
    assert winners == {0, 1}


def test_race_same_fruit_pickup_and_eat(chem: Chemistry) -> None:
    """Two bodies taking one fruit: exactly one wins, nothing duplicates."""
    for seed in range(10):
        cells = _race_cells(chem, "fruit", target_y=3)
        bodies = _bodies([(2, 3, 3), (4, 3, 3)], facing=[0, 2])
        cells, bodies, _ = _run(cells, bodies, _logits([{}] * 2, [PICK_UP] * 2), chem, seed=seed)
        held = sum(bool(bodies.inv_has[i, 0]) for i in range(2))
        assert held == 1 and _count(cells, chem, "fruit") == 0
        cells = _race_cells(chem, "fruit", target_y=3)
        bodies = _bodies([(2, 3, 3), (4, 3, 3)], facing=[0, 2])
        cells, bodies, _ = _run(cells, bodies, _logits([{}] * 2, [EAT] * 2), chem, seed=seed)
        fed = sum(float(bodies.energy[i]) > 150.0 for i in range(2))
        assert fed == 1 and _count(cells, chem, "fruit") == 0


@pytest.mark.slow
def test_jit_matches_eager(chem: Chemistry) -> None:
    """Jitted actions plus effects match one eager pass bit for bit."""
    cfg = BodyConfig()
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (3, 2, 2): "fruit", (5, 1, 2): "rock", (6, 2, 2): "wood"},
    )
    bodies = _bodies([(2, 2, 2), (5, 2, 2)], energy=[50.0, 100.0])
    logits = _logits([{}, {"signal": 0.5}], [EAT, DIG])
    key = jax.random.PRNGKey(7)
    energy_before, health_before = bodies.energy, bodies.health
    cells_e, bodies_e, expected_e = apply_actions(cells, bodies, logits, chem, cfg, key)
    bodies_e, reward_e = _effects(bodies_e, cells_e, chem, energy_before, health_before, expected_e, cfg)
    cells_j, bodies_j, expected_j = _run(cells, bodies, logits, chem, seed=7)
    bodies_j, reward_j = _effects(bodies_j, cells_j, chem, energy_before, health_before, expected_j, cfg)
    cells_j2, bodies_j2, _ = _run(cells, bodies, logits, chem, seed=7)
    _assert_cells_equal(cells_e, cells_j)
    _assert_cells_equal(cells_j, cells_j2)
    _assert_bodies_equal(bodies_e, bodies_j)
    assert np.array_equal(np.asarray(expected_e), np.asarray(expected_j))
    assert np.array_equal(np.asarray(reward_e), np.asarray(reward_j))


@pytest.mark.slow
def test_actions_compile_time(chem: Chemistry) -> None:
    """Lowering stays under 3 seconds and compile ignores body count.

    Timing splits trace plus HLO lowering from backend compile, as
    in the move compile test. Lowering the 2 body graph on an 8 cube
    must stay under 3 seconds. The ratio pair uses a 4 cube, which
    no other test compiles, so both compiles are fresh: the 16 body
    compile must stay within 1.5 times the 2 body compile, because
    the loop body compiles once.
    """
    cfg = BodyConfig()
    cells8 = initial_cells(Config(8, 8, 8), chem)
    cells4 = initial_cells(Config(4, 4, 4), chem)

    def timings(count: int, cells) -> tuple[float, float]:
        """Return lowering seconds and total compile seconds for one count."""
        bodies = _bodies([(2, 2, 2)] * count)
        logits = _logits([{}] * count, [NONE] * count)
        started = time.perf_counter()
        lowered = jax.jit(lambda c, b, lg, k: apply_actions(c, b, lg, chem, cfg, k)).lower(
            cells, bodies, logits, jax.random.PRNGKey(0)
        )
        lowered_at = time.perf_counter()
        lowered.compile()
        return lowered_at - started, time.perf_counter() - started

    lower_two, _ = timings(2, cells8)
    _, total_two = timings(2, cells4)
    _, total_sixteen = timings(16, cells4)
    assert lower_two < 3.0
    assert total_sixteen <= 1.5 * total_two


def test_inventory_lifo_pickup_place_eat(chem: Chemistry) -> None:
    """Three slots: pickup fills lowest empty; place and eat take the top filled."""
    cfg = BodyConfig(inventory_size=3)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "sand", (2, 2, 4): "seed"})
    bodies = _bodies_c3([(2, 2, 3)])
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [PICK_UP]), chem, cfg)
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, False, False]
    assert int(bodies.inv_mat[0, 0]) == _mid(chem, "sand")
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{"aim_yaw": 0.9}], [PICK_UP]), chem, cfg)
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, True, False]
    assert int(bodies.inv_mat[0, 1]) == _mid(chem, "seed")
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{"aim_yaw": 0.9}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (2, 2, 4)) == "seed"
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, False, False]
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [EAT]), chem, cfg)
    assert not bool(np.asarray(bodies.inv_has[0]).any())
    # Four steps each charge life_cost inside apply_actions; sand energy is 0.
    assert float(bodies.energy[0]) == pytest.approx(100.0 + float(chem.energy[_mid(chem, "sand")]) - 4 * cfg.life_cost)


def test_allow_place_false_blocks_placement(chem: Chemistry) -> None:
    """With allow_place off, place is a no-op and the item stays carried."""
    cfg = BodyConfig(allow_place=False)
    cells = _cells(chem, {(2, 1, 3): "rock"})
    bodies = _bodies_c3([(2, 2, 3)]).replace(
        inv_mat=jnp.zeros((1, 3), dtype=jnp.uint8).at[0, 0].set(jnp.uint8(_mid(chem, "sand"))),
        inv_has=jnp.zeros((1, 3), dtype=jnp.bool_).at[0, 0].set(True),
    )
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (3, 2, 3)) == "air"
    assert bool(bodies.inv_has[0, 0])


def _perf3_scene(chem):
    """Build the nine-agent perf3 golden scene with one contested brick."""
    cfg = BodyConfig(inventory_size=4)
    cells = initial_cells(Config(16, 10, 16), chem)
    names = chem.names
    mat = np.array(cells.material)
    mat[1:-1, 1:3, 1:-1] = names.index("soil")
    mat[8, 3, 8] = names.index("brick")
    mat[8, 3, 7] = names.index("fruit")
    mat[9, 3, 8] = names.index("soil")
    mat[11, 3, 11] = names.index("seed")
    cells = cells.replace(material=jnp.asarray(mat, jnp.uint8))
    pos = [(7, 3, 8), (7, 3, 8), (7, 3, 8), (7, 3, 8), (8, 3, 6), (8, 3, 10), (10, 3, 8), (11, 3, 12), (3, 3, 3)]
    facing = [0, 0, 0, 0, 1, 2, 2, 3, 0]
    count = len(pos)
    inv_mat = np.zeros((count, 4), np.uint8)
    inv_has = np.zeros((count, 4), bool)
    inv_mat[5, 3] = names.index("brick")
    inv_has[5, 3] = True
    bodies = Bodies(
        pos=jnp.asarray(pos, jnp.int32),
        facing=jnp.asarray(facing, jnp.int32),
        energy=jnp.full((count,), 100.0, jnp.float32),
        health=jnp.full((count,), 100.0, jnp.float32),
        body_temp=jnp.full((count,), 20.0, jnp.float32),
        grounded=jnp.ones((count,), jnp.bool_),
        inv_mat=jnp.asarray(inv_mat),
        inv_temp=jnp.zeros((count, 4), jnp.bfloat16),
        inv_age=jnp.zeros((count, 4), jnp.uint8),
        inv_burn=jnp.zeros((count, 4), jnp.uint8),
        inv_has=jnp.asarray(inv_has),
        alive=jnp.ones((count,), jnp.bool_),
    )
    logits = np.zeros((count, 13), np.float32)
    logits[0:4, 9] = 0.9
    logits[4, 8] = 0.9
    logits[5, 10] = 0.9
    logits[6, 11] = 0.9
    logits[7, 12] = 0.9
    logits[8, 1] = 0.9
    logits[8, 6] = 0.9
    return cfg, cells, bodies, logits


def _assert_perf3_step(cells, bodies, expected, t, golden) -> None:
    """Assert one perf3 step matches the golden snapshot field by field."""
    got_map = {f"cells_{f}": getattr(cells, f) for f in ("material", "temp", "charge", "burn", "age", "sound")}
    got_map.update(
        {
            f"bodies_{f}": getattr(bodies, f)
            for f in (
                "pos",
                "facing",
                "energy",
                "health",
                "inv_mat",
                "inv_temp",
                "inv_age",
                "inv_burn",
                "inv_has",
                "alive",
                "grounded",
            )
        }
    )
    got_map["expected"] = expected
    for name, got in got_map.items():
        want = golden[name][t]
        got_arr = np.asarray(got)
        if want.dtype.kind == "V":
            got_arr, want = got_arr.view(np.uint16), want.view(np.uint16)
        np.testing.assert_array_equal(got_arr, want)
    if t == 0:
        assert int(np.asarray(bodies.inv_has)[0:4].sum()) == 1


def test_apply_actions_matches_perf3_golden_and_conflict_order(chem: Chemistry) -> None:
    """Collapsed scatters match the git-pinned snapshot, conflict winner included."""
    cfg, cells, bodies, logits = _perf3_scene(chem)
    apply = jax.jit(lambda c, b, k: apply_actions(c, b, jnp.asarray(logits), chem, cfg, k))
    golden = np.load(Path(__file__).parent / "golden_perf3_actions.npz")
    keys = jax.random.split(jax.random.PRNGKey(777), 3)
    for t in range(3):
        cells, bodies, expected = apply(cells, bodies, keys[t])
        jax.block_until_ready(cells.material)
        _assert_perf3_step(cells, bodies, expected, t, golden)
