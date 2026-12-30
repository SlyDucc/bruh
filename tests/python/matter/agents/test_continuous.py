"""Check fractional actions, contact and subcell motion in the native adapter."""

import pytest
import torch
from _bodies_helpers import CFG, DIG, EAT, _bodies, _cells, _logits, _run

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.world import act_step
from evolutionary_neural_networks.sim_adapter.agents import SPATIAL_CHANNELS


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
