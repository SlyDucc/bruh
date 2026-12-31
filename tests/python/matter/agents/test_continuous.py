"""Check fractional actions, contact and subcell motion in the native adapter."""

import pytest
import torch
from _bodies_helpers import CFG, DIG, EAT, NONE, PLACE, _bodies, _cells, _logits, _run

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import act_step
from evolutionary_neural_networks.sim_adapter import environment
from evolutionary_neural_networks.sim_adapter.agents import SPATIAL_CHANNELS, compute_grounded


@pytest.mark.parametrize("count", (1, 2))
def test_aim_and_contact_share_the_same_pose_and_hit_cell(chem, count):
    cells = _cells(chem, {(3, 1, 3): "fruit"})
    bodies = _bodies([(2, 1, 2), (5, 1, 5)][:count]).continuous()
    logits = _logits([{"turn": 0.5, "move_forward": 0.25}] * count, [EAT] * count)
    samples = torch.full((count, SPATIAL_CHANNELS), -1.0)
    resolved = act_step(
        cells, bodies, logits, chem, CFG, randomness.key(27), bite_samples=samples, record_events=True
    ).resolved
    cells, moved, costs, events = resolved
    assert moved.pose[0, 6] == -0.5
    assert moved.facing[0] == 1
    assert costs[0].item() == pytest.approx(CFG.life_cost + CFG.turn_cost / 2 + CFG.move_cost / 4 + CFG.eat_cost)
    assert tuple(int(x[0]) for x in events[2:5]) == (3, 1, 3)
    assert events[5][0] == chem.names.index("fruit")
    assert cells.material[3, 1, 3] == chem.names.index("air")
    assert (samples[0, :3] >= 0).all() and (samples[1:] == -1).all()
    assert not bodies.pose.any()


def test_dig_fraction_stays_local_and_is_not_a_voice_channel(chem):
    cells = _cells(chem, {(3, 1, 2): "sand"})
    bodies = _bodies([(2, 1, 2)]).continuous()
    logits = torch.cat((_logits([{}], [DIG]), torch.tensor([[0.5]])), -1)
    cells, bodies, cost, events = _run(cells, bodies, logits, chem, record_events=True)
    assert bodies.pose[0, 9] == 0.5 and not events[0].any()
    assert not cells.dig_progress.any() and not bodies.signal.any()
    updated, bodies, second, _ = _run(cells, bodies, logits, chem, record_events=True)
    assert bodies.pose[0, 9] == 0 and torch.equal(cost, second)
    assert updated.dig_progress[3, 1, 2] == 1 or updated.material[3, 1, 2] != cells.material[3, 1, 2]


@pytest.mark.parametrize("count", (1, 2))
def test_surface_reach_uses_the_diagonal_distance_and_reports_the_meal(chem, count):
    cells = _cells(chem, {(3, 1, 2): "fruit", (3, 1, 3): "rock"})
    bodies = _bodies([(2, 1, 2), (5, 1, 5)][:count]).continuous()
    bodies.pose[0, 2] = -0.32
    logits = _logits([{"aim_yaw": 0.5}] * count, [EAT] * count)
    samples = torch.full((count, SPATIAL_CHANNELS), -1.0)
    outcome = act_step(cells, bodies, logits, chem, CFG, randomness.key(14), bite_samples=samples, record_events=True)
    cells, _, _, events = outcome.resolved
    assert tuple(int(x[0]) for x in events[2:5]) == (3, 1, 2)
    assert events[5][0] == chem.names.index("fruit") and cells.material[3, 1, 2] == chem.names.index("air")
    assert outcome.food_eaten[0] > 0 and (samples[0, :3] >= 0).all()


def test_body_in_a_neighboring_cell_blocks_placement_and_event(chem):
    cells = _cells(chem)
    bodies = _bodies([(2, 1, 2), (4, 1, 2)], inv=[(chem.names.index("clay"), 20, 0, 0, True)]).continuous()
    bodies.pose[1, 0] = -0.25
    logits = _logits([{}, {}], [PLACE, NONE])
    after, moved, _, events = _run(cells, bodies, logits, chem, record_events=True)
    assert moved.inv_has[0, 0] and not events[1].any()
    assert torch.equal(after.material, cells.material)
    bodies.pose[1, 0] = -0.1
    after, moved, _, events = _run(cells, bodies, logits, chem, record_events=True)
    assert not moved.inv_has[0, 0] and events[1][0]
    assert after.material[3, 1, 2] == chem.names.index("clay")


def test_footprint_support_and_material_change_at_sandbox_boundary(chem):
    bodies = _bodies([(2, 2, 2)]).continuous()
    bodies.pose[0, 0] = 0.25
    cells = _cells(chem, {(3, 1, 2): "rock"})
    assert not compute_grounded(bodies, cells, chem)[0]
    _, bodies, _ = _run(cells, bodies, _logits([{}]), chem)
    assert bodies.pose[0, 1].item() == pytest.approx((0.35**2 - 0.25**2) ** 0.5 - 0.35, abs=1e-6)
    assert compute_grounded(bodies, cells, chem)[0]
    assert environment.settle(bodies, cells, chem, CFG).grounded[0]
    cells.material[3, 2, 2] = chem.names.index("clay")
    after = environment.settle(bodies, cells, chem, CFG)
    assert after.pose[0, 0] <= 0.15 and not after.grounded[0]
    assert bodies.pose[0, 0] == 0.25


def test_settling_clears_the_lift_only_when_the_body_changes_level(chem):
    bodies = _bodies([(2, 1, 2), (5, 1, 5)]).continuous()
    bodies.pose[:, 1] = 0.3
    after = environment.settle(bodies, _cells(chem, {(2, 1, 2): "sand"}), chem, CFG)
    assert after.pos[:, 1].tolist() == [2, 1]
    torch.testing.assert_close(after.pose[:, 1], torch.tensor([0.0, 0.3]))
    assert not after.grounded[1]
