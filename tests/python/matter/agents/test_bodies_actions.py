"""Check body configuration, placement, health and feedback after Sim resolves commands."""

import numpy as np
import pytest
import torch
from _bodies_helpers import CFG, NONE, _bodies, _cells, _logits, _mid, _pos, _run

from evolutionary_neural_networks.scenarios.world import settle_step
from evolutionary_neural_networks.scenarios.world.step import learning_signal
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import (
    N_ACTIONS,
    BodyConfig,
    compute_grounded,
    is_passable,
    n_actions_for,
    occupancy_mask,
    scalar_inputs_for,
    sense_all,
    signal_array,
    signal_channels_for,
    signal_width,
)
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry
from evolutionary_neural_networks.tensors import tree_stack

AWAY = (3, 3, 3)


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
    bodies = _bodies([(2, 2, 2), (4, 4, 4), (0, 0, 0)], alive=[True, False, False])
    mats = torch.tensor([_mid(chem, n) for n in ("water", "rock", "air", "sand")], dtype=torch.uint8)
    assert is_passable(mats, chem).tolist() == [True, False, True, False]
    mask = occupancy_mask(bodies, (8, 8, 8))
    assert mask[2, 2, 2] and not mask[4, 4, 4] and not mask[0, 0, 0]


def test_gravity_fall_land_and_blocked_move(chem: Chemistry) -> None:
    """A body falls onto rock, grounds, and cannot enter rock."""
    cells = _cells(chem, {(3, 1, 3): "rock"}, size=8)
    bodies = _bodies([(3, 4, 3)])
    logits = _logits([{}], choices=[NONE])
    for want_y in (3, 2):
        cells, bodies, _ = _run(cells, bodies, logits, chem)
        assert _pos(bodies, 0) == (3, want_y, 3)
    assert bool(bodies.grounded[0])
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock"}, size=8)
    bodies = _bodies([(2, 2, 3)])
    _, bodies, expected = _run(cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem)
    assert _pos(bodies, 0) == (2, 2, 3)
    assert float(expected[0]) == pytest.approx(BodyConfig().life_cost)


def test_climb_ledge_and_jump_in_place(chem: Chemistry) -> None:
    """Jump plus forward climbs a ledge. Jump alone rises one cell."""
    cells = _cells(chem, {(2, 1, 3): "rock", (3, 2, 3): "rock", (5, 1, 5): "rock"})
    bodies = _bodies([(2, 2, 3), (5, 2, 5)])
    logits = _logits([{"move_forward": 1.0, "jump_climb": 1.0}, {"jump_climb": 1.0}], [NONE, NONE])
    _, bodies, _ = _run(cells, bodies, logits, chem)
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
    )
    assert _pos(bodies, 0)[0] == 2


def test_wade_in_liquid(chem: Chemistry) -> None:
    """A body in water is grounded and moves through water cells."""
    cells = _cells(chem, {(3, 1, 3): "water", (3, 2, 3): "water", (4, 2, 3): "water"})
    bodies = _bodies([(3, 2, 3)])
    _, bodies, _ = _run(cells, bodies, _logits([{"move_forward": 1.0}], [NONE]), chem)
    assert _pos(bodies, 0) == (4, 2, 3)
    assert bool(bodies.grounded[0])


def test_turn_and_side_move(chem: Chemistry) -> None:
    cfg = BodyConfig()
    cells = _cells(chem, {(2, 1, 2): "rock", (4, 1, 4): "rock"})
    bodies = _bodies([(2, 2, 2), (4, 2, 4)], facing=[0, 1])
    logits = _logits([{"turn": 1.0, "move_forward": 1.0}, {"move_side": 1.0}], [NONE, NONE])
    _, bodies, expected = _run(cells, bodies, logits, chem)
    assert int(bodies.facing[0]) == 1 and _pos(bodies, 0) == (2, 2, 3)
    assert _pos(bodies, 1) == (3, 2, 4)
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.move_cost + cfg.turn_cost)
    assert float(expected[1]) == pytest.approx(cfg.life_cost + cfg.move_cost)
    # Turn-only: position holds and expected step cost includes turn_cost.
    cells = _cells(chem, {(2, 1, 2): "rock"})
    bodies = _bodies([(2, 2, 2)], facing=[0])
    _, bodies, expected = _run(cells, bodies, _logits([{"turn": 1.0}], [NONE]), chem)
    assert int(bodies.facing[0]) == 1 and _pos(bodies, 0) == (2, 2, 2)
    assert float(expected[0]) == pytest.approx(cfg.life_cost + cfg.turn_cost)


def test_burial_nudge_and_crush(chem: Chemistry) -> None:
    """Free space above nudges a buried body; trapped bodies crush."""
    cells = _cells(
        chem,
        {(2, 1, 2): "rock", (2, 2, 2): "sand", (5, 1, 5): "rock", (5, 2, 5): "sand", (5, 3, 5): "sand"},
    )
    bodies = _bodies([(2, 2, 2), (5, 2, 5)])

    after = environment.settle(bodies, cells, chem, CFG)
    crush = bodies.health - after.health
    assert _pos(after, 0) == (2, 3, 2) and float(crush[0]) == 0.0
    assert _pos(after, 1) == (5, 2, 5) and float(crush[1]) == 15.0
    assert bool(after.grounded[0])


def test_contact_burn_thermal_starve_damage(chem: Chemistry) -> None:
    """Neighbor damage, burning, heat, and starvation each harm by formula."""
    cells = _cells(
        chem,
        {
            (2, 1, 2): "rock",
            (3, 2, 2): "fire",
            (2, 1, 5): "rock",
            (5, 1, 2): "rock",
            (5, 1, 5): "rock",
        },
        temps={(5, 2, 2): 300.0},
        burns={(2, 2, 5): 3},
    )
    bodies = _bodies([(2, 2, 2), (2, 2, 5), (5, 2, 2), (5, 2, 5)], energy=[100.0, 100.0, 100.0, 0.0])

    bodies, reward = settle_step(bodies, cells, chem, BodyConfig(), bodies.energy, bodies.health, torch.zeros(4))
    assert [float(v) for v in bodies.health] == pytest.approx([95.0, 92.0, 96.6, 96.0])
    assert float(bodies.body_temp[2]) == pytest.approx(62.0)
    assert [float(v) for v in reward] == pytest.approx([-5.0, -8.0, -3.4, -4.0], abs=1e-3)


def test_oxygen_and_drowning(chem):
    cfg = BodyConfig()
    deep = _cells(chem, {(2, 2, 2): "water", (2, 3, 2): "water", (4, 2, 2): "water"})
    shallow = _cells(chem, {(2, 2, 2): "water"})
    bodies = _bodies([(2, 2, 2), (4, 2, 2)]).replace(oxygen=torch.ones(2))
    zeros = torch.zeros(2)

    def effects(b, c):
        return environment.settle(b, c, chem, cfg)

    top = _cells(chem, {(2, 7, 2): "water"})
    at_surface = bodies.replace(pos=bodies.pos.clone(), oxygen=zeros)
    at_surface.pos[0, 1] = 7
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


@pytest.mark.parametrize("channels,actions,scalars", [(0, 13, 16), (1, 13, 19), (3, 15, 21)])
def test_signal_shapes_and_legacy_stores(channels, actions, scalars):
    cfg = BodyConfig(signal_channels=channels)
    assert n_actions_for(cfg) == actions
    assert scalar_inputs_for(cfg) == scalars
    assert signal_channels_for(scalars) == channels
    bodies = tree_stack([_bodies([(1, 1, 1)]), _bodies([(2, 2, 2)])])
    blank = signal_array(bodies, cfg)
    assert blank.shape == (2, 1, signal_width(cfg)) and not blank.any()
    assert signal_width(cfg) == max(1, channels)
    assert bodies.oxygen_fraction().eq(1).all()
    stored = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.bfloat16)
    adjusted = signal_array(bodies.replace(signal=stored), cfg)
    expected = torch.tensor([[[1.0, 2.0, 0.0]], [[3.0, 4.0, 0.0]]])
    torch.testing.assert_close(adjusted, expected[..., : signal_width(cfg)])


def test_feedback_ignores_dead_bodies_and_refunds_expected_costs():
    before = torch.tensor([[100.0, 100.0, 100.0]])
    cost = torch.tensor([[1.0, 1.0, 1.0]])
    energy = torch.tensor([[99.0, 109.0, 0.0]])
    health = torch.tensor([[100.0, 96.0, 0.0]])
    alive = torch.tensor([[True, True, False]])
    feedback = learning_signal(alive, energy, health, before, before, cost, BodyConfig(health_m_weight=0.5))
    torch.testing.assert_close(feedback, torch.tensor([[0.0, 8.0, 0.0]]))


def _harm(chem, cells, bodies, config=CFG):
    return settle_step(bodies, cells, chem, config, bodies.energy, bodies.health, torch.zeros_like(bodies.energy))


def test_fire_harms_from_every_side_once(chem) -> None:
    sides = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    fires = [tuple(p + s for p, s in zip(AWAY, side, strict=True)) for side in sides]
    bodies = _bodies([AWAY], energy=[50.0])
    for fire in fires:
        assert float(_harm(chem, _cells(chem, {fire: "fire"}), bodies)[0].health[0]) == 95, fire
    cells = _cells(chem, dict.fromkeys(fires, "fire"), burns={AWAY: 1})
    assert float(_harm(chem, cells, bodies, BodyConfig(fire_damage=7.0))[0].health[0]) == 100 - 5 - 7


def test_limits_of_energy_health_and_temperature(chem) -> None:
    """The bodies are well fed, hungry, over both limits, out of energy, cold, and dead."""
    bodies = _bodies(
        [(1 + i, 1, 1) for i in range(6)],
        energy=[80.0, 70.0, 170.0, -3.0, 50.0, 170.0],
        health=[50.0, 50.0, 100.0, 50.0, 50.0, 30.0],
        temps=[20.0, 20.0, 20.0, 20.0, -20.0, 90.0],
        alive=[True] * 5 + [False],
    )
    after, reward = _harm(chem, _cells(chem), bodies)
    cold = 0.85 * -20 + 0.15 * 20
    chill = CFG.temp_harm_rate * (CFG.temp_comfort_lo - cold)
    np.testing.assert_allclose(after.energy, [80, 70, 150, 0, 50, 170])
    np.testing.assert_allclose(after.health, [50.5, 50, 100, 46, 50 - chill, 30], rtol=1e-6)
    np.testing.assert_allclose(after.body_temp, [20, 20, 20, 20, cold, 90], rtol=1e-6)
    np.testing.assert_allclose(reward, [0.5, 0, -20, 3 - 4, -chill, 0], rtol=1e-5)
    np.testing.assert_array_equal(after.alive, [True] * 5 + [False])


def test_a_body_breathes_with_only_its_airway_under_water(chem) -> None:
    bodies = _bodies([AWAY]).replace(oxygen=torch.tensor([0.5]))
    after, _ = _harm(chem, _cells(chem, {(3, 4, 3): "water"}), bodies)
    assert float(after.oxygen[0]) == 0.5 + CFG.oxygen_recovery


def test_burial_under_a_body_and_under_the_top(chem) -> None:
    """A buried body stays and takes damage below another body and below the top shell. A dead one is left alone."""
    cells = _cells(chem, {(2, 2, 2): "sand", (4, 6, 4): "sand", (6, 2, 6): "sand"})
    cells.material[:, 7] = 0  # Air in the top shell.
    bodies = _bodies([(2, 2, 2), (2, 3, 2), (4, 6, 4), (6, 2, 6)], alive=[True, True, True, False])
    after, _ = _harm(chem, cells, bodies)
    crush = bodies.health - after.health
    np.testing.assert_array_equal(after.pos, bodies.pos)
    np.testing.assert_allclose(crush, [CFG.crush_damage, 0, CFG.crush_damage, 0])


def test_support_and_occupancy_count_only_living_bodies(chem) -> None:
    """The bodies stand on a living body, stand on a dead one, float in water, and hang in the air."""
    cells = _cells(chem, {(5, 4, 5): "water"})
    spots = [(2, 4, 2), (2, 3, 2), (4, 4, 4), (4, 3, 4), (5, 4, 5), (1, 4, 1)]
    bodies = _bodies(spots, alive=[True, True, True, False, True, True])
    grounded = compute_grounded(bodies, cells, chem)
    assert np.asarray(grounded)[[0, 2, 4, 5]].tolist() == [True, False, True, False]
    shared = _bodies([AWAY, AWAY], alive=[True, False])
    assert bool(occupancy_mask(shared, (8, 8, 8))[AWAY])


def test_grounded_and_occupancy_keep_world_axes(chem):
    spots = [(1, 2, 3), (1, 3, 3), (1, 4, 3), (4, 1, 4)]
    bodies = tree_stack([_bodies(spots), _bodies(spots, alive=[False, True, False, True])])
    cells = tree_stack([_cells(chem), _cells(chem, {(1, 1, 3): "rock"})])
    mask = occupancy_mask(bodies, cells.material.shape)
    assert mask.shape == cells.material.shape
    assert mask.sum((1, 2, 3)).tolist() == [4, 2]
    assert compute_grounded(bodies, cells, chem).tolist() == [[False, True, True, True], [True, False, True, True]]
