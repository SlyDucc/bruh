"""Tests for rigid bodies and conflict-free actions (ADR 0012, slice 7).

Grids are 8 by 8 by 8, so interior coordinates run from 1 to 6.
Logit vectors are built by name from a spec dict. The interact
choice sets logits 7..12 to -1 with 1 at the chosen index. Leaving
the choice out keeps all six at zero, which ties to none.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import NONE, _bodies, _cells, _logits, _mid, _pos, _run

from evolutionary_neural_networks.matter.agents.actions import N_ACTIONS
from evolutionary_neural_networks.matter.agents.bodies import (
    BodyConfig,
    apply_body_effects,
    is_passable,
    occupancy_mask,
    resolve_burial,
)
from evolutionary_neural_networks.matter.chemistry import Chemistry

pytestmark = pytest.mark.xdist_group("passes")


def _effects_jit(chem: Chemistry, cfg: BodyConfig):
    """Return body effects jitted once.

    The shared `_effects` helper calls `apply_body_effects` eagerly,
    so every op in its graph compiles per call shape (213 compiles).
    Zero extra damage stays the test premise.
    """
    return jax.jit(lambda b, c, eb, hb, ex: apply_body_effects(b, c, chem, cfg, eb, hb, ex, jnp.zeros_like(hb)))


def _f32(values) -> jax.Array:
    """Return one float32 array built in numpy and transferred once."""
    return jnp.asarray(np.array(values, dtype=np.float32))


def test_config_defaults() -> None:
    """BodyConfig defaults match the slice 7 constants."""
    cfg = BodyConfig()
    assert cfg.dig_strength == 60.0 and cfg.eat_max_hardness == 15.0 and cfg.push_strength == 30.0
    assert cfg.life_cost == 0.25 and cfg.move_cost == 0.35 and cfg.action_cost == 0.5
    assert cfg.turn_cost == 0.05 and cfg.eat_cost == 0.1
    assert cfg.signal_cost == 0.1 and cfg.signal_amp == 2.0
    assert cfg.crush_damage == 15.0 and cfg.fire_damage == 8.0 and cfg.starve_damage == 4.0
    assert N_ACTIONS == 13


def test_passable_and_occupancy(chem: Chemistry) -> None:
    """Liquid and gas pass; living bodies mark the occupancy mask only.

    One local jit compiles both subject calls once instead of
    eager op-per-call.
    """
    bodies = _bodies([(2, 2, 2), (4, 4, 4), (0, 0, 0)], alive=[True, False, False])
    run_both = jax.jit(lambda m: (is_passable(m, chem), occupancy_mask(bodies, (8, 8, 8))))
    mats = np.array([_mid(chem, n) for n in ("water", "rock", "air", "sand")], dtype=np.uint8)
    passable, mask = run_both(jnp.asarray(mats))
    assert [bool(v) for v in np.array(passable)] == [True, False, True, False]
    mask = np.array(mask)
    assert mask[2, 2, 2] and not mask[4, 4, 4] and not mask[0, 0, 0]


def test_gravity_fall_land_and_blocked_move(chem: Chemistry, canonical_pass_jits) -> None:
    """A body falls onto rock, grounds, and cannot enter rock.

    Two-step fall on the canonical 8 cube: the session
    canonical apply-actions jit compiles this shape once and the
    blocked-move step below reuses it.

    The redundant eager `compute_grounded` recheck is gone;
    grounded after landing is asserted on the jit step output
    above, and `compute_grounded` still runs inside that jit
    (2.5 s / 73 compiles).
    """
    cells = _cells(chem, {(3, 1, 3): "rock"}, size=8)
    bodies = _bodies([(3, 4, 3)])
    logits = _logits([{}], choices=[NONE])
    for want_y in (3, 2):
        cells, bodies, _ = _run(cells, bodies, logits, chem, runner=canonical_pass_jits["apply_actions"])
        assert _pos(bodies, 0) == (3, want_y, 3)
    assert bool(bodies.grounded[0])
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock"}, size=8)
    bodies = _bodies([(2, 2, 3)])
    _, bodies, expected = _run(
        cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _pos(bodies, 0) == (2, 2, 3)
    assert float(expected[0]) == pytest.approx(BodyConfig().life_cost)


def test_climb_ledge_and_jump_in_place(chem: Chemistry, canonical_pass_jits) -> None:
    """Jump plus forward climbs a ledge; jump alone rises one cell.

    Un-slowed at the tiny size: one eager action
    step on the 8 cube. This is the fast sibling for the slow
    step-up curriculum gate in tests/python/test_step_up.py.

    Both steps use the session canonical jit; the cold excess is
    that jit first-use compile for the 2-body shape, shared
    session-wide (1.3 s / 11 compiles, 0.3 s warm). No eager
    subject call remains to cut in this test.
    """
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)])
    logits = _logits([{"move_forward": 1.0, "jump_climb": 1.0}, {"jump_climb": 1.0}], [NONE, NONE])
    _, bodies, _ = _run(cells, bodies, logits, chem, runner=canonical_pass_jits["apply_actions"])
    assert _pos(bodies, 0) == (3, 3, 3)
    assert _pos(bodies, 1) == (5, 3, 5)
    # A two-high wall is not climbable in one jump: the forward cell at
    # jump height is rock, so the body stays on its own column.
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock", (3, 3, 3): "rock"})
    bodies = _bodies([(2, 2, 3)])
    _, bodies, _ = _run(
        cells,
        bodies,
        _logits([{"move_forward": 1.0, "jump_climb": 1.0}], [NONE]),
        chem,
        runner=canonical_pass_jits["apply_actions"],
    )
    assert _pos(bodies, 0)[0] == 2


def test_wade_in_liquid(chem: Chemistry, canonical_pass_jits) -> None:
    """A body in water is grounded and moves through water cells.

    The eager `compute_grounded` precheck is dropped; grounded
    after the water move is asserted on
    the jit output below.
    """
    cells = _cells(chem, {(3, 1, 3): "water", (3, 2, 3): "water", (4, 2, 3): "water"})
    bodies = _bodies([(3, 2, 3)])
    _, bodies, _ = _run(
        cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert _pos(bodies, 0) == (4, 2, 3)
    assert bool(bodies.grounded[0])


def test_turn_and_side_move(chem: Chemistry, canonical_pass_jits) -> None:
    """Turn applies before moving, charges turn_cost, and side intent follows the right basis."""
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 2): "rock", (4, 1, 4): "rock"})
    bodies = _bodies([(2, 2, 2), (4, 2, 4)], facing=[0, 1])
    logits = _logits([{"turn": 1.0, "move_forward": 1.0}, {"move_side": 1.0}], [NONE, NONE])
    _, bodies, expected = _run(cells, bodies, logits, chem, runner=canonical_pass_jits["apply_actions"])
    assert int(bodies.facing[0]) == 1 and _pos(bodies, 0) == (2, 2, 3)
    assert _pos(bodies, 1) == (3, 2, 4)
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.move_cost + cfg.turn_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost + cfg.move_cost)
    # Turn-only: position holds and expected step cost includes turn_cost.
    cells = _cells(chem, {(2, 1, 2): "rock"})
    bodies = _bodies([(2, 2, 2)], facing=[0])
    _, bodies, expected = _run(
        cells, bodies, _logits([{"turn": 1.0}], [NONE]), chem, runner=canonical_pass_jits["apply_actions"]
    )
    assert int(bodies.facing[0]) == 1 and _pos(bodies, 0) == (2, 2, 2)
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.turn_cost)


def test_burial_nudge_and_crush(chem: Chemistry) -> None:
    """Free space above nudges a buried body; trapped bodies crush.

    `resolve_burial` runs under one local jit instead of eager
    op-per-call (213 compiles).
    """
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (2, 2, 2): "sand", (5, 1, 5): "rock", (5, 2, 5): "sand", (5, 3, 5): "sand"},
    )
    bodies = _bodies([(2, 2, 2), (5, 2, 5)])
    run_burial = jax.jit(lambda b, c: resolve_burial(b, c, chem, BodyConfig()))
    bodies, crush = run_burial(bodies, cells)
    assert _pos(bodies, 0) == (2, 3, 2) and float(crush[0]) == 0.0
    assert _pos(bodies, 1) == (5, 2, 5) and float(crush[1]) == 15.0
    assert bool(bodies.grounded[0])


def test_contact_burn_thermal_starve_damage(chem: Chemistry) -> None:
    """Neighbor damage, burning, heat, and starvation each harm by formula.

    Effects run through `_effects_jit` (one compile)
    instead of the eager `_effects` helper.
    """
    cells = _cells(
        chem,
        {
            (2, 1, 2): "rock",
            (3, 2, 2): "fire",
            (2, 1, 5): "rock",
            (2, 2, 5): "rock",
            (5, 1, 2): "rock",
            (5, 2, 2): "rock",
            (5, 1, 5): "rock",
        },
        temps={(5, 2, 2): 300.0},
        burns={(2, 2, 5): 3},
    )
    bodies = _bodies([(2, 2, 2), (2, 2, 5), (5, 2, 2), (5, 2, 5)], energy=[100.0, 100.0, 100.0, 0.0])
    bodies, reward = _effects_jit(chem, BodyConfig())(
        bodies, cells, _f32([100.0, 100.0, 100.0, 0.0]), _f32([100.0] * 4), _f32([0.0] * 4)
    )
    assert [float(v) for v in bodies.health] == pytest.approx([95.0, 92.0, 96.6, 96.0])
    assert float(bodies.body_temp[2]) == pytest.approx(62.0)
    assert [float(v) for v in reward] == pytest.approx([-5.0, -8.0, -3.4, -4.0], abs=1e-3)


def test_oxygen_and_drowning(chem):
    from evolutionary_neural_networks.matter.agents.senses import sense_all

    cfg = BodyConfig()
    deep = _cells(chem, {(2, 2, 2): "water", (2, 3, 2): "water", (4, 2, 2): "water"})
    shallow = _cells(chem, {(2, 2, 2): "water"})
    bodies = _bodies([(2, 2, 2), (4, 2, 2)]).replace(oxygen=jnp.ones(2))
    zeros = jnp.zeros(2)
    effects = jax.jit(lambda b, c: apply_body_effects(b, c, chem, cfg, b.energy, b.health, zeros, zeros)[0])
    top = _cells(chem, {(2, 7, 2): "water"})
    at_surface = bodies.replace(pos=bodies.pos.at[0, 1].set(7), oxygen=zeros)
    assert effects(at_surface, top).oxygen[0] == 1 / 8
    for _ in range(31):
        bodies = effects(bodies, deep)
    np.testing.assert_allclose(bodies.oxygen, [1 / 32, 1])
    np.testing.assert_allclose(bodies.health, [100, 100])
    _, scalar, _ = sense_all(deep, bodies, chem, cfg)
    np.testing.assert_allclose(scalar[:, 15], bodies.oxygen)
    bodies = effects(bodies, deep)
    np.testing.assert_allclose(bodies.health, [95, 100])
    recovered = effects(bodies, shallow)
    assert recovered.oxygen[0] == 1 / 8 and recovered.health[0] >= 95
    for _ in range(19):
        bodies = effects(bodies, deep)
    np.testing.assert_array_equal(bodies.alive, [False, True])
    assert effects(bodies, shallow).oxygen[0] == 0
