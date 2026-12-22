"""Tests for contested body actions, inventory stacks, and the perf3 golden."""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from _bodies_helpers import (
    EAT,
    NONE,
    PICK_UP,
    PLACE,
    _bodies,
    _bodies_c3,
    _cells,
    _count,
    _logits,
    _mat,
    _mid,
    _pos,
    _race_bodies,
    _run,
    _run_cfg,
)

from evolutionary_neural_networks.matter.agents.actions import apply_actions
from evolutionary_neural_networks.matter.agents.bodies import Bodies, BodyConfig
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry

pytestmark = pytest.mark.xdist_group("passes")


def _race_cells8(chem: Chemistry, target_name: str, target_y: int = 2):
    """_race_cells placements on the canonical 8 cube."""
    placements = {(2, 1, 3): "rock", (3, 1, 3): "rock", (4, 1, 3): "rock"}
    placements[(3, target_y, 3)] = target_name
    if target_y == 3:
        placements.update({(2, 2, 3): "rock", (4, 2, 3): "rock"})
    return _cells(chem, placements, size=8)


def test_race_same_move_target(chem: Chemistry, canonical_pass_jits) -> None:
    """Two bodies moving into one cell: exactly one enters, fairly.

    The seed-invariant cells, bodies,
    and logits build once outside the loop; only the key varies.
    Jitted calls never mutate their inputs, so all 10 seeds and
    asserts stay identical.
    """
    winners = set()
    cells = _race_cells8(chem, "air")
    bodies = _race_bodies()
    logits = _logits([{"move_forward": 1.0}] * 2, [NONE, NONE])
    for seed in range(10):
        _, moved, _ = _run(cells, bodies, logits, chem, seed=seed, runner=canonical_pass_jits["apply_actions"])
        spots = [_pos(moved, 0), _pos(moved, 1)]
        assert spots[0] != spots[1]
        assert sum(spot == (3, 2, 3) for spot in spots) == 1
        winners.add(0 if spots[0] == (3, 2, 3) else 1)
    assert winners == {0, 1}


def test_race_same_fruit_pickup_and_eat(chem: Chemistry, canonical_pass_jits) -> None:
    """Two bodies taking one fruit: exactly one wins, nothing duplicates.

    Both scenes and logit sets build once outside the seed loop;
    all 10 seeds stay.
    """
    cells = _race_cells8(chem, "fruit", target_y=3)
    bodies = _bodies([(2, 3, 3), (4, 3, 3)], facing=[0, 2])
    pickup_logits = _logits([{}] * 2, [PICK_UP] * 2)
    eat_logits = _logits([{}] * 2, [EAT] * 2)
    for seed in range(10):  # all 10 seeds run
        cells_out, bodies_out, _ = _run(
            cells,
            bodies,
            pickup_logits,
            chem,
            seed=seed,
            runner=canonical_pass_jits["apply_actions"],
        )
        held = sum(bool(bodies_out.inv_has[i, 0]) for i in range(2))
        assert held == 1 and _count(cells_out, chem, "fruit") == 0
        cells_out, bodies_out, _ = _run(
            cells, bodies, eat_logits, chem, seed=seed, runner=canonical_pass_jits["apply_actions"]
        )
        fed = sum(float(bodies_out.energy[i]) > 150.0 for i in range(2))
        assert fed == 1 and _count(cells_out, chem, "fruit") == 0


@pytest.mark.slow
def test_actions_compile_time(chem: Chemistry) -> None:
    """Lowering stays under 3 seconds and compile ignores body count.

    Timing splits trace plus HLO lowering from backend compile, as
    in the move compile test. Lowering the 2 body graph on an 8 cube
    must stay under 3 seconds. The ratio pair uses a 4 cube, which
    no other test compiles, so both compiles are fresh: the 16 body
    compile must stay within 1.5 times the 2 body compile, because
    the loop body compiles once.

    Fast sibling: `test_race_same_move_target` (default canonical actions).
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
    """Three slots: pickup fills lowest empty; place and eat take the top filled.

    The grid shrinks 8 cubed to 6 cubed (every placement still
    fits, facing unchanged), which cuts the eager `_cells` setup
    and the `_run_cfg` graph size (1.4 s / 9 compiles).
    The one compile left is the cached inv-3 jit, built once.
    """
    cfg = BodyConfig(inventory_size=3)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit", (2, 2, 4): "seed"}, size=6)
    bodies = _bodies_c3([(2, 2, 3)])
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [PICK_UP]), chem, cfg)
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, False, False]
    assert int(bodies.inv_mat[0, 0]) == _mid(chem, "fruit")
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{"aim_yaw": 0.9}], [PICK_UP]), chem, cfg)
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, True, False]
    assert int(bodies.inv_mat[0, 1]) == _mid(chem, "seed")
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{"aim_yaw": 0.9}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (2, 2, 4)) == "seed"
    assert np.asarray(bodies.inv_has[0]).tolist() == [True, False, False]
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [EAT]), chem, cfg)
    assert not bool(np.asarray(bodies.inv_has[0]).any())
    assert float(bodies.energy[0]) == pytest.approx(
        100.0 + float(chem.energy[_mid(chem, "fruit")]) - 4 * cfg.life_cost - cfg.eat_cost
    )


def test_allow_place_false_blocks_placement(chem: Chemistry) -> None:
    """With allow_place off, place is a no-op and the item stays carried.

    The carried sand is built in numpy and transferred once each,
    instead of two eager `.at.set` scatters.
    """
    cfg = BodyConfig(allow_place=False)
    cells = _cells(chem, {(2, 1, 3): "rock"})
    inv_mat = np.zeros((1, 3), dtype=np.uint8)
    inv_has = np.zeros((1, 3), dtype=bool)
    inv_mat[0, 0] = _mid(chem, "sand")
    inv_has[0, 0] = True
    bodies = _bodies_c3([(2, 2, 3)]).replace(inv_mat=jnp.asarray(inv_mat), inv_has=jnp.asarray(inv_has))
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [PLACE]), chem, cfg)
    assert _mat(cells, chem, (3, 2, 3)) == "air"
    assert bool(bodies.inv_has[0, 0])


def _perf3_scene(chem):
    """Build the nine-agent perf3 golden scene with one contested brick.

    The golden predates the turn and eat costs of ADR 0028, so the scene sets both to zero.
    """
    cfg = BodyConfig(inventory_size=4, turn_cost=0.0, eat_cost=0.0)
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
    # Scalar fields are built in numpy and transferred
    # once each, instead of eager `jnp.full`/`ones`/`zeros` kernels.
    bodies = Bodies(
        pos=jnp.asarray(np.array(pos, dtype=np.int32)),
        facing=jnp.asarray(np.array(facing, dtype=np.int32)),
        energy=jnp.asarray(np.full((count,), 100.0, dtype=np.float32)),
        health=jnp.asarray(np.full((count,), 100.0, dtype=np.float32)),
        body_temp=jnp.asarray(np.full((count,), 20.0, dtype=np.float32)),
        grounded=jnp.asarray(np.ones((count,), dtype=bool)),
        inv_mat=jnp.asarray(inv_mat),
        inv_temp=jnp.asarray(np.zeros((count, 4), dtype=ml_dtypes.bfloat16)),
        inv_age=jnp.asarray(np.zeros((count, 4), dtype=np.uint8)),
        inv_burn=jnp.asarray(np.zeros((count, 4), dtype=np.uint8)),
        inv_has=jnp.asarray(inv_has),
        alive=jnp.asarray(np.ones((count,), dtype=bool)),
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


@pytest.mark.slow
def test_apply_actions_matches_perf3_golden_and_conflict_order(chem: Chemistry) -> None:
    """Collapsed scatters match the git-pinned snapshot, conflict winner included.

    The 16 by 10 by 16 scene and golden stay pinned (non-canonical
    grid and inventory, so a local jit compiles once instead of
    the canonical apply-actions jit).

    The pinned scene and golden shapes cannot shrink (3.2 s /
    38 compiles), so this goes slow with its full 3-step
    bit-exact asserts intact. Fast siblings:
    `test_race_same_move_target` and
    `test_race_same_fruit_pickup_and_eat` (default) cover conflict
    order and fairness on the canonical cube.
    """
    # The reference predates ADR 0022 and uses a single 0.5-energy dig on soil.
    soil = _mid(chem, "soil")
    chem = chem.replace(dig_steps=chem.dig_steps.at[soil].set(1), dig_cost=chem.dig_cost.at[soil].set(0.5))
    cfg, cells, bodies, logits = _perf3_scene(chem)
    apply = jax.jit(lambda c, b, k: apply_actions(c, b, jnp.asarray(logits), chem, cfg, k))
    golden = np.load(Path(__file__).parent / "golden_perf3_actions.npz")
    keys = jax.random.split(jax.random.PRNGKey(777), 3)
    for t in range(3):
        cells, bodies, expected = apply(cells, bodies, keys[t])
        jax.block_until_ready(cells.material)
        _assert_perf3_step(cells, bodies, expected, t, golden)
