"""Verify that inventory masking applies to the complete joint decision and transfers with the policy."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    exploration,
    lineage,
    partners,
    search,
    seasonal,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, select
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.viewer import joint_catalog


def _scores(count):
    keys = randomness.split(randomness.key(149), count)
    move = torch.zeros(count, 2)
    tool = torch.zeros(count, 2, 1 + len(AIMS) * (KINDS - 1))
    return move, tool, torch.zeros(count, 3), keys


def _verb(choice):
    return (choice[:, 1] + len(AIMS) - 1) // len(AIMS)


def test_forbidden_tools_do_not_boost_the_motion_score_or_block_partial_inventory():
    scores = _scores(3)
    move, tool = scores[:2]
    move[:, 0] = 1
    # Put the highest score at the end of the place range and the next score at the start of the pickup range.
    tool[:, 1, 3 * len(AIMS)] = 4
    tool[:, 0, len(AIMS) + 1] = 2
    unmasked = select(*scores, 0)
    assert _verb(unmasked).tolist() == [3, 3, 3]
    masked = select(*scores, 0, inventory=torch.tensor([0.0, 1.0, 0.5]))
    assert masked[:, 0].tolist() == [0, 1, 1]
    assert _verb(masked).tolist() == [2, 3, 3]
    tool[:, 0, len(AIMS) + 1] = 10
    assert _verb(select(*scores, 0, inventory=torch.tensor([0.0, 1.0, 0.5]))).tolist() == [2, 3, 2]


@pytest.mark.parametrize(("fill", "blocked"), [(0.0, 3), (1.0, 2)])
def test_exploration_redistributes_only_the_blocked_verb_and_retains_all_aims(fill, blocked):
    scores = _scores(8192)
    baseline = select(*scores, 1)
    masked = select(*scores, 1, inventory=torch.full((len(baseline),), fill))
    keep = _verb(baseline) != blocked
    assert torch.equal(masked[keep], baseline[keep])
    assert torch.equal(masked[:, [0, 2]], baseline[:, [0, 2]])
    kinds = _verb(masked)
    assert (kinds != blocked).all()
    assert torch.unique(masked[:, 1]).numel() == 1 + (KINDS - 2) * len(AIMS)
    counts = torch.bincount(kinds, minlength=KINDS)
    assert ((counts[counts > 0] - len(masked) / (KINDS - 1)).abs() < 150).all()


def test_adaptive_confidence_ignores_forbidden_scores_for_both_choices():
    scores = _scores(128)
    count = len(scores[0])
    rates = exploration.Rates(torch.zeros(count, 2), torch.full((count, 2), 30.0))
    expected = select(*scores, 0.05, inventory=torch.zeros(count), rates=rates)
    scores[1][:, 1, 2 * len(AIMS) + 1] = 20
    observed = select(*scores, 0.05, inventory=torch.zeros(count), rates=rates)
    assert torch.equal(observed, expected)


def _parent():
    return replace(
        checkpoint.initialize(17),
        lifetime_rate=0.7,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )


@pytest.mark.parametrize("continuous", [False, True])
def test_mask_uses_each_bodys_actual_inventory_and_persists_in_rollouts(tmp_path, continuous):
    agent = _parent()
    if continuous:
        agent = replace(agent, steering=torch.zeros(steering.WIDTH))
    game = climate.Trial(climate.Climate(12), years=1, explore=1, habitat="wind_plain")
    masked = replace(agent, inventory_mask=True)
    path = tmp_path / "transfer"
    checkpoint.save(path, masked, 3)
    restored = checkpoint.initialize(0, path)
    assert restored.inventory_mask and joint_catalog.readouts(path / "values.npz")[1] is None
    partners.check_checkpoint(path)
    assert partners.pair(masked, restored).inventory_mask
    with pytest.raises(ValueError, match="inventory mask"):
        partners.pair(agent, restored)
    family = lineage.Family.sample(restored, 9, 2)
    assert family.member(1).inventory_mask and family.broadcast(2, 2)[0].inventory_mask
    with pytest.raises(ValueError, match="inventory mask"):
        family.with_reference(agent)
    data = climate.collect(restored, game, 81001, 4, detail=False, record=True)
    kind = data["actions"][..., 7:13].argmax(-1)
    held = data["edits"][..., 3].astype(bool)
    assert not np.any(((kind == 3) & ~held) | ((kind == 2) & held))
    before = climate.collect(agent, game, 81001, 4, detail=False, record=True)
    assert np.any((before["actions"][..., 7:13].argmax(-1) == 3) & (before["edits"][..., 3] == 0))


def test_old_checkpoint_has_no_mask_and_bad_settings_fail(tmp_path):
    path = tmp_path / "old"
    checkpoint.save(path, _parent(), 7)
    assert not checkpoint.initialize(0, path).inventory_mask
    args = ["--start", str(path), "--out", str(tmp_path / "out")]
    assert not seasonal.parse_args(args).inventory_mask
    assert seasonal.parse_args([*args, "--inventory-mask"]).inventory_mask
    with np.load(path / "values.npz") as data:
        assert "inventory_mask" not in data
        values = dict(data)
    for invalid in (np.array([True]), np.array(1), np.array("false")):
        np.savez(path / "values.npz", **values, inventory_mask=invalid)
        with pytest.raises(ValueError, match="inventory mask"):
            checkpoint.initialize(0, path)
