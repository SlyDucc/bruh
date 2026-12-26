"""Check which interactions a body is refused, which cell fields each one moves, and what the vocal signals store."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _bodies_helpers import (
    DIG,
    EAT,
    PICK_UP,
    PLACE,
    PUSH,
    _assert_bodies_equal,
    _bodies,
    _cells,
    _logits,
    _mid,
    _run,
    _run_cfg,
)

from evolutionary_neural_networks.matter.agents.actions import apply_actions
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig
from evolutionary_neural_networks.matter.agents.signals import _apply_signal
from evolutionary_neural_networks.matter.cells import Cells
from evolutionary_neural_networks.matter.fluids.flow import enable_flow

pytestmark = pytest.mark.xdist_group("passes")

BODY, TARGET, BEYOND = (2, 1, 3), (3, 1, 3), (4, 1, 3)
FIELDS = ("material", "temp", "burn", "age", "dig_progress")


def _scene(chem, target, *, beyond="air"):
    """Give the target cell and the cell beyond it values that no action writes by accident."""
    cells = _cells(chem, {TARGET: target, BEYOND: beyond}, {TARGET: 40, BEYOND: 50}, {TARGET: 2}, {TARGET: 3})
    return cells.replace(dig_progress=cells.material * 0 + 1)


def _holding(chem, name):
    return (_mid(chem, name), 60.0, 7, 8, True)


def _values(cells, site):
    return [int(getattr(cells, name)[site]) for name in FIELDS]


@pytest.mark.parametrize(
    ("choice", "target", "held", "other"),
    [
        (PICK_UP, "sand", "fruit", None),  # The hand is full.
        (PICK_UP, "soil", None, None),  # Soil cannot be carried.
        (PLACE, "air", None, None),
        (PLACE, "water", "sand", None),
        (PUSH, "sand", None, BEYOND),  # A body is in the way.
    ],
)
def test_refused_interaction_changes_nothing(chem, canonical_pass_jits, choice, target, held, other) -> None:
    cells = _scene(chem, target)
    held = held and _holding(chem, held)
    bodies = _bodies([BODY, other or (6, 1, 6)], alive=[True, other is not None], inv=[held, None])
    after, acted, cost = _run(
        cells, bodies, _logits([{}] * 2, [choice, 0]), chem, 0, canonical_pass_jits["apply_actions"]
    )
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(after, name), getattr(cells, name), err_msg=name)
    assert float(cost[0]) == BodyConfig().life_cost
    _assert_bodies_equal(acted.replace(energy=bodies.energy, grounded=bodies.grounded), bodies)


def test_push_stops_at_the_edge_of_the_world(chem, canonical_pass_jits) -> None:
    cells = _cells(chem, {(6, 1, 3): "sand"}).replace(material=_cells(chem, {(6, 1, 3): "sand"}).material.at[7].set(0))
    logits = _logits([{}], [PUSH])
    after, _, _ = _run(cells, _bodies([(5, 1, 3)]), logits, chem, runner=canonical_pass_jits["apply_actions"])
    np.testing.assert_array_equal(after.material, cells.material)


def test_each_interaction_moves_every_field_of_the_cell(chem, canonical_pass_jits) -> None:
    """The rows are material, temperature, burn, age, and dig progress of the target and of the cell beyond."""
    air, sand, fruit = (_mid(chem, name) for name in ("air", "sand", "fruit"))
    empty, untouched = [air, 40, 0, 0, 0], [air, 50, 0, 0, 1]
    for choice, target, held, want, want_beyond in (
        (PUSH, "sand", None, [air, 50, 0, 0, 0], [sand, 40, 2, 3, 0]),
        (PICK_UP, "sand", None, empty, untouched),
        (EAT, "fruit", None, empty, untouched),
        (DIG, "sand", None, empty, untouched),
        (PLACE, "air", "fruit", [fruit, 60, 8, 7, 0], untouched),
    ):
        cells, bodies = _scene(chem, target), _bodies([BODY], inv=[held and _holding(chem, held)])
        cells, bodies, _ = _run(
            cells, bodies, _logits([{}], [choice]), chem, runner=canonical_pass_jits["apply_actions"]
        )
        assert (_values(cells, TARGET), _values(cells, BEYOND)) == (want, want_beyond), choice
        assert bool(bodies.inv_has[0, 0]) == (choice == PICK_UP)


def test_push_updates_the_flow_of_the_cells_it_changed(chem) -> None:
    """The pressure becomes that of a world that starts with these cells, and only the changed cells stop moving."""
    start = enable_flow(_cells(chem, {TARGET: "sand"}), chem)
    start = start.replace(velocity_m_s=start.velocity_m_s + 1)
    after, _, _ = _run(start, _bodies([BODY]), _logits([{}], [PUSH]), chem)
    fresh = enable_flow(Cells(**{name: getattr(after, name) for name in Cells.__dataclass_fields__}), chem)
    assert not np.array_equal(fresh.pressure_pa, start.pressure_pa)
    np.testing.assert_array_equal(after.pressure_pa, fresh.pressure_pa)
    moving = np.asarray(after.velocity_m_s[1]) > 0
    assert not moving[TARGET] and not moving[BEYOND] and moving[BODY]


def test_a_body_eats_from_its_hand_when_it_aims_outside_the_world(chem, canonical_pass_jits) -> None:
    bodies = _bodies([(6, 1, 3)], energy=[50.0], inv=[_holding(chem, "rot")])
    logits = _logits([{}], [EAT])
    _, bodies, cost = _run(_cells(chem), bodies, logits, chem, runner=canonical_pass_jits["apply_actions"])
    assert not bool(bodies.inv_has[0, 0])
    assert float(bodies.energy[0] + cost[0]) == pytest.approx(50 + 5)
    assert float(bodies.health[0]) == 95  # Rot is poisonous, also from the hand.


def test_food_harder_than_the_limit_is_refused(chem) -> None:
    cells, bodies = _scene(chem, "fruit"), _bodies([BODY])
    cells, bodies, _ = _run_cfg(cells, bodies, _logits([{}], [EAT]), chem, BodyConfig(eat_max_hardness=9.0))
    assert _values(cells, TARGET)[0] == _mid(chem, "fruit") and float(bodies.energy[0]) < 100


def test_action_events_report_the_material_before_and_after(chem) -> None:
    run = jax.jit(
        lambda c, b, lg: apply_actions(c, b, lg, chem, BodyConfig(), jax.random.PRNGKey(0), record_events=True)
    )
    cells = _cells(chem, {TARGET: "clay"})  # Clay takes three hits.
    want = [(False, "clay", "clay"), (False, "clay", "clay"), (True, "clay", "air")]
    bodies = _bodies([BODY])
    for dug, before, after in want:
        cells, bodies, _, events = run(cells, bodies, _logits([{}], [DIG]))
        assert [np.asarray(value)[0] for value in events] == [
            dug,
            False,
            *TARGET,
            _mid(chem, before),
            _mid(chem, after),
        ]


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("channels", [0, 2])
def test_signal_of_either_sign(chem, channels, allowed) -> None:
    """Without channels the size of logit 6 is a sound. With channels, logits 6 and 13 are stored with their sign."""
    cfg = BodyConfig(signal_channels=channels, allow_signal=allowed)
    bodies = _bodies([BODY]).replace(signal=jnp.ones((1, max(1, channels))))
    logits = jnp.zeros(14).at[jnp.array([6, 12, 13])].set(jnp.array([-0.5, 9.0, 0.25]))
    cells, bodies, cost = _apply_signal(_cells(chem), bodies, cfg, jnp.int32(0), *BODY, logits, jnp.bool_(True))
    stored, sound = ([-0.5, 0.25], 0) if channels else ([0], 0.5 * cfg.signal_amp)
    np.testing.assert_allclose(bodies.signal[0], np.array(stored) * allowed)
    assert float(cells.sound.sum()) == sound * allowed
    assert float(cost) == pytest.approx(cfg.signal_cost * (0.75 if channels else 0.5) * allowed)
