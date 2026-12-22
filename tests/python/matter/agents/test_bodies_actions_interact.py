"""Tests for body interact actions: eat, dig, push, pickup, and place."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from _bodies_helpers import (
    DIG,
    EAT,
    NONE,
    PICK_UP,
    PLACE,
    PUSH,
    _bodies,
    _cells,
    _count,
    _logits,
    _mat,
    _mid,
    _pos,
    _run,
    _with_charge,
)

from evolutionary_neural_networks.matter.agents.bodies import BodyConfig, apply_body_effects
from evolutionary_neural_networks.matter.chemistry import Chemistry

pytestmark = pytest.mark.xdist_group("passes")


def _effects_jit(chem: Chemistry, cfg: BodyConfig):
    """Return body effects jitted once.

    The shared `_effects` helper calls `apply_body_effects` eagerly,
    so every op in its graph compiles per call. Zero extra damage
    stays the test premise, as in the helper.
    """
    return jax.jit(lambda b, c, eb, hb, ex: apply_body_effects(b, c, chem, cfg, eb, hb, ex, jnp.zeros_like(hb)))


def _with_inv(bodies, entries):
    """Return `bodies` with slot-0 inventory from `entries`, built in numpy.

    One transfer per inventory field replaces the helper's
    five eager `.at.set` scatters per filled entry.
    Entries are `(mat_id, temp, age, burn, has)` tuples or `None`.
    """
    count = len(entries)
    inv_mat = np.zeros((count, 1), dtype=np.uint8)
    inv_temp = np.zeros((count, 1), dtype=ml_dtypes.bfloat16)
    inv_age = np.zeros((count, 1), dtype=np.uint8)
    inv_burn = np.zeros((count, 1), dtype=np.uint8)
    inv_has = np.zeros((count, 1), dtype=bool)
    for i, entry in enumerate(entries):
        if entry is not None:
            inv_mat[i, 0], inv_temp[i, 0], inv_age[i, 0], inv_burn[i, 0], inv_has[i, 0] = entry
    return bodies.replace(
        inv_mat=jnp.asarray(inv_mat),
        inv_temp=jnp.asarray(inv_temp),
        inv_age=jnp.asarray(inv_age),
        inv_burn=jnp.asarray(inv_burn),
        inv_has=jnp.asarray(inv_has),
    )


def _f32(values) -> jax.Array:
    """Return one float32 array built in numpy and transferred once."""
    return jnp.asarray(np.array(values, dtype=np.float32))


def test_reward_walk_zero_and_eat_positive(chem: Chemistry, canonical_pass_jits) -> None:
    """Walking gives a zero signal; eating fruit gives a positive one."""
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock"}, size=8)
    bodies = _bodies([(2, 2, 3)], health=[100.0])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert float(cells.sound[1, 1, 1]) == pytest.approx(cfg.passive_move_sound, abs=0.01)
    effects = _effects_jit(chem, cfg)
    bodies, reward = effects(bodies, cells, _f32([100.0]), _f32([100.0]), expected)
    assert float(reward[0]) == pytest.approx(0.0, abs=1e-4)
    assert float(bodies.energy[0]) == pytest.approx(100.0 - cfg.life_cost - cfg.move_cost)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit"}, size=8)
    bodies = _bodies([(2, 2, 3)], energy=[50.0])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{}], [EAT]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    bodies, reward = effects(bodies, cells, _f32([50.0]), _f32([100.0]), expected)
    assert float(reward[0]) == pytest.approx(60.0, abs=1e-3)


def test_eat_variants(chem: Chemistry, canonical_pass_jits) -> None:
    """Eat fruit and rot from cells, then food carried in inventory."""
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (3, 2, 2): "fruit", (2, 1, 5): "rock", (3, 2, 5): "rot"},
    )
    bodies = _bodies([(2, 2, 2), (2, 2, 5)], energy=[50.0, 50.0])
    cells, bodies, _ = _run(
        cells, bodies, _logits([{}] * 2, [EAT] * 2), chem, runner=canonical_pass_jits["apply_actions"]
    )
    cfg = BodyConfig()
    step = cfg.life_cost + cfg.eat_cost
    assert _mat(cells, chem, (3, 2, 2)) == "air" and _mat(cells, chem, (3, 2, 5)) == "air"
    assert [float(v) for v in bodies.energy] == pytest.approx([110.0 - step, 55.0 - step])
    assert [float(v) for v in bodies.health] == pytest.approx([100.0, 95.0])
    cells = _cells(chem, {(5, 1, 2): "rock", (5, 1, 5): "rock", (6, 2, 5): "rock"})
    fruit = _mid(chem, "fruit")
    bodies = _with_inv(_bodies([(5, 2, 2), (5, 2, 5)], energy=[50.0, 50.0]), [(fruit, 20.0, 0, 0, True)] * 2)
    cells, bodies, _ = _run(
        cells, bodies, _logits([{}] * 2, [EAT] * 2), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert [float(v) for v in bodies.energy] == pytest.approx([110.0 - step, 50.0 - step])
    assert not bool(bodies.inv_has[0, 0]) and bool(bodies.inv_has[1, 0])
    assert _mat(cells, chem, (6, 2, 5)) == "rock"


def test_pickup_and_place_conservation(chem: Chemistry, canonical_pass_jits) -> None:
    """Pick up copies the payload; place writes it back exactly once."""
    cells = _cells(
        chem,
        {(2, 1, 3): "rock", (3, 2, 3): "sand"},
        temps={(3, 2, 3): 25.0},
        burns={(3, 2, 3): 2},
        ages={(3, 2, 3): 3},
    )
    bodies = _bodies([(2, 2, 3)])
    assert _count(cells, chem, "sand") == 1
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PICK_UP]), chem, runner=canonical_pass_jits["apply_actions"])
    assert bool(bodies.inv_has[0, 0]) and int(bodies.inv_mat[0, 0]) == _mid(chem, "sand")
    assert float(bodies.inv_temp[0, 0]) == 25.0
    assert int(bodies.inv_age[0, 0]) == 3 and int(bodies.inv_burn[0, 0]) == 2
    assert _mat(cells, chem, (3, 2, 3)) == "air" and _count(cells, chem, "sand") == 0
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PLACE]), chem, runner=canonical_pass_jits["apply_actions"])
    assert _mat(cells, chem, (3, 2, 3)) == "sand" and _count(cells, chem, "sand") == 1
    assert float(cells.temp[3, 2, 3]) == 25.0 and int(cells.age[3, 2, 3]) == 3
    assert int(cells.burn[3, 2, 3]) == 2 and not bool(bodies.inv_has[0, 0])


def test_dig_success_and_blocked(chem: Chemistry, canonical_pass_jits) -> None:
    """Only completed digs change the material. Rock resists every attempt."""
    cfg = BodyConfig()
    cells = _cells(
        chem,
        {
            (2, 1, 3): "rock",
            (3, 2, 3): "wood",
            (2, 1, 5): "rock",
            (3, 2, 5): "rock",
            (5, 1, 2): "rock",
            (6, 2, 2): "soil",
            (5, 1, 5): "rock",
            (6, 2, 5): "brick",
        },
    )
    bodies = _bodies([(2, 2, 3), (2, 2, 5), (5, 2, 2), (5, 2, 5)])
    totals = np.zeros(4)
    for step in range(8):
        choices = [DIG if step < n else NONE for n in (5, 8, 2, 8)]
        cells, bodies, expected = _run(
            cells, bodies, _logits([{}] * 4, choices), chem, runner=canonical_pass_jits["apply_actions"]
        )
        totals += np.asarray(expected) - cfg.life_cost
        if step == 0:
            assert float(cells.sound[1, 1, 1]) == pytest.approx(cfg.passive_dig_sound, abs=0.01)
        if step < 4:
            assert _mat(cells, chem, (3, 2, 3)) == "wood"
        if step < 7:
            assert _mat(cells, chem, (6, 2, 5)) == "brick"
    np.testing.assert_allclose(totals, [15, 0, 4, 25])
    assert not np.any(cells.dig_progress)
    # Wood breaks into ash and brick into clay.
    assert _mat(cells, chem, (3, 2, 3)) == "ash" and _mat(cells, chem, (3, 2, 5)) == "rock"
    assert _mat(cells, chem, (6, 2, 2)) == "air" and _mat(cells, chem, (6, 2, 5)) == "clay"


def test_inedible_ground_and_inventory(chem, canonical_pass_jits):
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "soil", (2, 1, 5): "rock"})
    bodies = _with_inv(_bodies([(2, 2, 3), (2, 2, 5)]), [None, (_mid(chem, "clay"), 20, 0, 0, True)])
    cells, bodies, costs = _run(
        cells, bodies, _logits([{}, {}], [EAT, EAT]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    cfg = BodyConfig()
    assert _mat(cells, chem, (3, 2, 3)) == "soil"
    assert bodies.inv_has[1, 0]
    np.testing.assert_allclose(costs, cfg.life_cost + cfg.eat_cost)


@pytest.mark.parametrize("name, hits, cost", [("sand", 1, 1), ("mud", 1, 2), ("soil", 2, 4), ("clay", 3, 8)])
def test_dig_interrupted(chem, canonical_pass_jits, name, hits, cost):
    site = (3, 2, 3)
    cells = _cells(chem, {(2, 1, 3): "rock", site: name})
    bodies = _bodies([(2, 2, 3)])
    for action in [DIG, NONE] + [DIG] * (hits - 1):
        cells, bodies, expected = _run(
            cells, bodies, _logits([{}], [action]), chem, runner=canonical_pass_jits["apply_actions"]
        )
        assert float(expected[0]) == pytest.approx(0.25 + (cost / hits if action == DIG else 0))
        if action == NONE and hits > 1:
            assert _mat(cells, chem, site) == name and cells.dig_progress[site] == 1
    assert _mat(cells, chem, site) == "air" and cells.dig_progress[site] == 0


def test_push_success_and_blocked(chem: Chemistry, canonical_pass_jits) -> None:
    """Push moves light payloads; mass blocks rock and metal."""
    cfg = BodyConfig()
    cells = _cells(
        chem,
        {
            (3, 2, 3): "sand",
            (2, 1, 3): "rock",
            (3, 1, 3): "rock",
            (4, 1, 3): "rock",
            (3, 2, 5): "rock",
            (2, 1, 5): "rock",
            (4, 1, 5): "rock",
        },
    )
    bodies = _bodies([(2, 2, 3), (2, 2, 5)])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{}] * 2, [PUSH] * 2), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (4, 2, 3)) == "sand" and _mat(cells, chem, (3, 2, 3)) == "air"
    assert _mat(cells, chem, (3, 2, 5)) == "rock" and _count(cells, chem, "sand") == 1
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.action_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost)
    cells = _cells(
        chem,
        {
            (6, 2, 2): "metal",
            (5, 1, 2): "rock",
            (6, 1, 2): "rock",
            (5, 2, 5): "wood",
            (4, 1, 5): "rock",
            (6, 1, 5): "rock",
        },
    )
    bodies = _bodies([(5, 2, 2), (4, 2, 5)])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{}] * 2, [PUSH] * 2), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (6, 2, 5)) == "wood" and _mat(cells, chem, (5, 2, 5)) == "air"
    assert _mat(cells, chem, (6, 2, 2)) == "metal" and _count(cells, chem, "wood") == 1
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost + cfg.action_cost)


def test_interact_blocked_when_target_occupied_by_other(chem: Chemistry, canonical_pass_jits) -> None:
    """Eat, dig, pickup, push, and place refuse a cell held by another body."""
    cfg = BodyConfig()
    # Eat: fruit under body B stays, and A gains no food energy.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "fruit"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)], energy=[50.0, 100.0])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{}, {}], [EAT, NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (3, 2, 3)) == "fruit"
    assert float(bodies.energy[0]) == pytest.approx(50.0 - cfg.life_cost - cfg.eat_cost)
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.eat_cost)
    assert _pos(bodies, 1) == (3, 2, 3) and float(bodies.health[1]) == pytest.approx(100.0)
    assert not bool(np.asarray(bodies.inv_has).any())
    # Dig: wood under body B does not break.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "wood"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{}, {}], [DIG, NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (3, 2, 3)) == "wood"
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert _pos(bodies, 1) == (3, 2, 3) and float(bodies.health[1]) == pytest.approx(100.0)
    assert not bool(np.asarray(bodies.inv_has).any())
    # Pick up: sand and its payload under body B stay in the cell.
    cells = _cells(
        chem,
        {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "sand"},
        temps={(3, 2, 3): 25.0},
        burns={(3, 2, 3): 2},
        ages={(3, 2, 3): 3},
    )
    bodies = _bodies([(2, 2, 3), (3, 2, 3)])
    cells, bodies, _ = _run(
        cells, bodies, _logits([{}, {}], [PICK_UP, NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (3, 2, 3)) == "sand"
    assert float(cells.temp[3, 2, 3]) == 25.0 and int(cells.age[3, 2, 3]) == 3 and int(cells.burn[3, 2, 3]) == 2
    assert _pos(bodies, 1) == (3, 2, 3)
    assert not bool(np.asarray(bodies.inv_has).any())
    # Push: sand under body B is not pushed into the empty cell beyond.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (3, 2, 3): "sand", (4, 1, 3): "rock"})
    bodies = _bodies([(2, 2, 3), (3, 2, 3)])
    cells, bodies, expected = _run(
        cells, bodies, _logits([{}, {}], [PUSH, NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (3, 2, 3)) == "sand" and _mat(cells, chem, (4, 2, 3)) == "air"
    assert float(expected[0]) == pytest.approx(cfg.life_cost)
    assert _pos(bodies, 1) == (3, 2, 3) and float(bodies.health[1]) == pytest.approx(100.0)
    # Place: sand is not placed into the air cell held by body B.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock"})
    bodies = _with_inv(_bodies([(2, 2, 3), (3, 2, 3)]), [(_mid(chem, "sand"), 20.0, 0, 0, True), None])
    cells, bodies, _ = _run(
        cells, bodies, _logits([{}, {}], [PLACE, NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (3, 2, 3)) == "air"
    assert bool(bodies.inv_has[0, 0]) and int(bodies.inv_mat[0, 0]) == _mid(chem, "sand")
    assert _pos(bodies, 1) == (3, 2, 3) and not bool(bodies.inv_has[1, 0])


def test_charge_cleared_on_place_eat_dig_pickup_and_moved_on_push(chem: Chemistry, canonical_pass_jits) -> None:
    """Place, eat, dig, and pickup clear charge; push moves it without doubling."""
    # Place onto a charged empty cell yields a placed cell with no charge.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock"}), {(3, 2, 3): 5})
    bodies = _with_inv(_bodies([(2, 2, 3)]), [(_mid(chem, "sand"), 20.0, 0, 0, True)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PLACE]), chem, runner=canonical_pass_jits["apply_actions"])
    assert _mat(cells, chem, (3, 2, 3)) == "sand" and int(cells.charge[3, 2, 3]) == 0
    # Eat clears the charge of the eaten cell.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)], energy=[50.0])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [EAT]), chem, runner=canonical_pass_jits["apply_actions"])
    assert _mat(cells, chem, (3, 2, 3)) == "air" and int(cells.charge[3, 2, 3]) == 0
    # Dig clears the charge of the dug cell.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "wood"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)])
    for hit in range(5):
        cells, bodies, _ = _run(cells, bodies, _logits([{}], [DIG]), chem, runner=canonical_pass_jits["apply_actions"])
        if hit < 4:
            assert int(cells.charge[3, 2, 3]) == 5
    assert _mat(cells, chem, (3, 2, 3)) == "ash" and int(cells.charge[3, 2, 3]) == 0
    # Pick up clears the charge of the emptied cell.
    cells = _with_charge(_cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "sand"}), {(3, 2, 3): 5})
    bodies = _bodies([(2, 2, 3)])
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PICK_UP]), chem, runner=canonical_pass_jits["apply_actions"])
    assert _mat(cells, chem, (3, 2, 3)) == "air" and int(cells.charge[3, 2, 3]) == 0
    assert bool(bodies.inv_has[0, 0])
    # Push moves charge to the destination, zeroes the source, and conserves the sum.
    cells = _with_charge(
        _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "sand", (4, 1, 3): "rock"}),
        {(3, 2, 3): 5, (4, 2, 3): 0},
    )
    bodies = _bodies([(2, 2, 3)])
    charge_before = int(np.asarray(cells.charge, dtype=np.int64).sum())
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PUSH]), chem, runner=canonical_pass_jits["apply_actions"])
    assert _mat(cells, chem, (4, 2, 3)) == "sand" and _mat(cells, chem, (3, 2, 3)) == "air"
    assert int(cells.charge[4, 2, 3]) == 5 and int(cells.charge[3, 2, 3]) == 0
    assert int(np.asarray(cells.charge, dtype=np.int64).sum()) == charge_before


@pytest.mark.parametrize(
    ("action", "name", "left", "moved"),
    [(PUSH, "soil", "air", 90), (PICK_UP, "clay", "air", 0), (EAT, "rot", "air", 0)],
    ids=["push", "pick_up", "eat"],
)
def test_moisture_follows_a_pushed_block_and_leaves_an_emptied_cell(
    chem: Chemistry, canonical_pass_jits, action, name, left, moved
) -> None:
    """Push carries moisture with the block. No interact action leaves moisture behind in air."""
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (4, 1, 3): "rock", (3, 2, 3): name})
    cells = cells.replace(moisture=cells.moisture.at[3, 2, 3].set(90))
    cells, _, _ = _run(
        cells, _bodies([(2, 2, 3)]), _logits([{}], [action]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _mat(cells, chem, (3, 2, 3)) == left
    assert int(cells.moisture[3, 2, 3]) == 0 and int(cells.moisture[4, 2, 3]) == moved


def test_carried_block_keeps_its_moisture(chem: Chemistry, canonical_pass_jits) -> None:
    """Pick up stores the moisture of the block, and place writes it back once."""
    site = (3, 2, 3)
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", site: "clay"})
    cells = cells.replace(moisture=cells.moisture.at[site].set(90))
    bodies = _bodies([(2, 2, 3)]).replace(inv_moisture=jnp.zeros((1, 1), jnp.uint8))
    runner = canonical_pass_jits["apply_actions"]
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PICK_UP]), chem, runner=runner)
    assert _mat(cells, chem, site) == "air" and int(cells.moisture[site]) == 0
    assert bool(bodies.inv_has[0, 0]) and int(bodies.inv_moisture[0, 0]) == 90
    cells, bodies, _ = _run(cells, bodies, _logits([{}], [PLACE]), chem, runner=runner)
    assert _mat(cells, chem, site) == "clay" and int(cells.moisture[site]) == 90
    assert not bool(bodies.inv_has[0, 0]) and int(np.asarray(cells.moisture, dtype=np.int64).sum()) == 90


def test_signal_and_threshold(chem: Chemistry, canonical_pass_jits) -> None:
    """A strong signal sounds and costs; a weak signal does neither."""
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 3): "rock", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)])
    logits = _logits([{"signal": 1.0}, {"signal": 0.1}], [NONE, NONE])
    cells, bodies, expected = _run(cells, bodies, logits, chem, runner=canonical_pass_jits["apply_actions"])
    assert float(cells.sound[1, 1, 1]) == pytest.approx(cfg.signal_amp, abs=0.01)
    assert float(cells.sound[2, 1, 2]) == 0.0
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.signal_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost)


def test_none_choice_on_tie_and_dead_skip(chem: Chemistry, canonical_pass_jits) -> None:
    """Zero choice logits mean none; dead bodies never act or pay."""
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "fruit", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)], energy=[50.0, 50.0], alive=[False, True])
    logits = _logits([{"move_forward": 1.0}, {"move_forward": 1.0}])
    cells, bodies, expected = _run(cells, bodies, logits, chem, runner=canonical_pass_jits["apply_actions"])
    assert _pos(bodies, 0) == (2, 2, 3) and float(bodies.energy[0]) == 50.0
    assert float(expected[0]) == 0.0 and _mat(cells, chem, (3, 2, 3)) == "fruit"
    assert _pos(bodies, 1) == (6, 2, 5)


def test_shared_dig_progress_and_replacement(chem, canonical_pass_jits):
    from evolutionary_neural_networks.matter.step import run_tick

    site = (3, 2, 3)
    cells = _cells(chem, {(2, 1, 3): "rock", (4, 1, 3): "rock", site: "soil"})
    bodies = _bodies([(2, 2, 3), (4, 2, 3)], facing=[0, 2])
    runner = canonical_pass_jits["apply_actions"]
    first, bodies, _ = _run(cells, bodies, _logits([{}, {}], [DIG, NONE]), chem, runner=runner)
    assert first.dig_progress[site] == 1
    second, _, _ = _run(first, bodies, _logits([{}, {}], [NONE, DIG]), chem, runner=runner)
    assert _mat(second, chem, site) == "air" and second.dig_progress[site] == 0

    def replace_site(cells, chem, key, phase):
        return cells.replace(material=cells.material.at[site].set(chem.names.index("clay")))

    changed = run_tick(first, chem, jax.random.PRNGKey(0), 0, passes=(replace_site,))
    assert changed.dig_progress[site] == 0


def test_push_works_in_a_world_without_moisture(chem: Chemistry) -> None:
    """`Cells.moisture` is optional, so actions leave a missing field out."""
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 1, 3): "rock", (4, 1, 3): "rock", (3, 2, 3): "soil"})
    bodies = _bodies([(2, 2, 3)])
    after, _, _ = _run(cells.replace(moisture=None), bodies, _logits([{}], [PUSH]), chem)
    assert after.moisture is None and _mat(after, chem, (4, 2, 3)) == "soil"
