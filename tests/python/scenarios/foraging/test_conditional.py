"""Check independent conditioning of interaction and direction across observations and inherited policies."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    conditional,
    diversity,
    lineage,
    partners,
    search,
    seasonal,
    variation,
)
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, select
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS, SPATIAL_CELLS, SPATIAL_CHANNELS
from evolutionary_neural_networks.viewer import joint_catalog


def _scores(count):
    generator = torch.Generator().manual_seed(223)
    keys = randomness.split(randomness.key(13), count)
    motion = torch.randn(count, 7, generator=generator)
    tools = torch.randn(count, 7, conditional.DIRECTIONS + 1, generator=generator)
    signals = torch.randn(count, 3, generator=generator)
    return motion, tools, signals, keys


def _senses(count):
    generator = torch.Generator().manual_seed(475)
    scalar = torch.randn(count, SCALAR_INPUTS, generator=generator)
    scalar[:, 8] = torch.arange(count).remainder(3) / 2
    spatial = torch.randn(count, SPATIAL_CELLS, SPATIAL_CHANNELS, generator=generator)
    return SimpleNamespace(scalar=scalar, spatial=spatial)


def _parent():
    return replace(
        checkpoint.initialize(3),
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
    )


def _verb(choice):
    return (choice[:, 1] + len(AIMS) - 1) // len(AIMS)


@pytest.mark.parametrize("epsilon", [0.0, 0.31, 1.0])
def test_neutral_transfer_and_random_aims_preserve_the_original_draw(epsilon):
    count = 257
    state = _senses(count)
    scores = _scores(count)
    fill = state.scalar[:, 8]
    old = select(*scores, epsilon, inventory=fill)
    assert conditional.project(None, state) is None
    zeros = torch.zeros(conditional.WIDTH)
    response = conditional.project(zeros, state)
    assert torch.equal(old, select(*scores, epsilon, inventory=fill, response=response))
    if epsilon == 1.0:
        random = conditional.project(torch.randn_like(zeros), state)
        assert torch.equal(old, select(*scores, epsilon, inventory=fill, response=random))


def test_direction_changes_do_not_bid_for_the_verb_or_its_motion():
    count = 512
    obs = _senses(count)
    scores = _scores(count)
    fill = obs.scalar[:, 8]
    original = select(*scores, 0.0, inventory=fill)
    weights = torch.zeros(2, conditional.WIDTH // 2)
    directions = weights[:, conditional.FEATURES + KINDS : conditional.FEATURES + conditional.OUTPUTS]
    directions[:] = torch.arange(conditional.DIRECTIONS).float() * 20
    changed = select(*scores, 0.0, inventory=fill, response=conditional.project(weights.flatten(), obs))
    assert set(_verb(original).tolist()) == set(range(KINDS))
    assert torch.equal(original[:, [0, 2]], changed[:, [0, 2]])
    assert torch.equal(_verb(original), _verb(changed))
    assert torch.equal(changed[:, 1], _verb(original) * len(AIMS))


def test_no_interaction_can_win_while_moving_without_overriding_inventory_rules():
    obs = _senses(3)
    motion, tools, call, keys = _scores(3)
    tools.zero_()
    motion.zero_()
    motion[:, 3] = 2
    tools[:, :, 2 * len(AIMS) + 1] = 4
    weights = torch.zeros(2, conditional.WIDTH // 2)
    weights[1, conditional.FEATURES] = 6
    response = conditional.project(weights.flatten(), obs)
    result = select(motion, tools, call, keys, 0, inventory=obs.scalar[:, 8], response=response)
    assert _verb(result).tolist() == [0, 3, 0]
    assert result[:, 0].tolist() == [3, 3, 3]


def test_spatial_inputs_can_change_a_direction_without_changing_another_body():
    obs = _senses(4)
    obs.scalar.zero_()
    obs.spatial.zero_()
    obs.scalar[:, 8] = torch.tensor([0, 1, 0.5, 1])
    obs.spatial[:3, 11, 4] = 1
    weights = torch.zeros(2, conditional.WIDTH // 2)
    weights[1, SCALAR_INPUTS + 11 * SPATIAL_CHANNELS + 4] = 1
    weights[1, -1] = 1
    offsets, aims = conditional.project(weights.flatten(), obs)
    assert not offsets.any() and not aims[:, :-1].any()
    torch.testing.assert_close(aims[:, -1], torch.tensor([0, 0.5**0.5, 0.5 / (1.25**0.5), 0]))
    rows = weights.flatten().repeat(4, 1)
    rows[1].zero_()
    _, separate = conditional.project(rows, obs)
    assert not separate[1].any()
    assert torch.equal(separate[2], aims[2])


def test_checkpoint_transfer_resume_partner_preview_and_bad_shapes(tmp_path):
    old = tmp_path / "old"
    checkpoint.save(old, _parent(), 0)
    args = ["--start", str(old), "--out", str(tmp_path / "out")]
    assert seasonal._founder(seasonal.parse_args(args)).conditional_weights is None
    parent = seasonal._founder(seasonal.parse_args([*args, "--conditional-actions"]))
    assert not parent.conditional_weights.any()
    modified = replace(parent, conditional_weights=torch.linspace(-1, 1, conditional.WIDTH))
    new = tmp_path / "g0001"
    checkpoint.save(new, modified, 1)
    resume = seasonal.parse_args(["--start", str(new), "--out", str(tmp_path / "next")])
    loaded = seasonal._founder(resume)
    assert resume.conditional_actions
    assert torch.equal(loaded.conditional_weights, modified.conditional_weights)
    assert joint_catalog.readouts(new / "values.npz")[1] is None
    pair = partners.expand(partners.pair(parent, modified), 2)
    assert torch.equal(
        pair.conditional_weights, torch.stack([parent.conditional_weights, modified.conditional_weights] * 2)
    )
    with np.load(new / "values.npz") as archive:
        fields = dict(archive)
    fields["conditional_weights"] = np.zeros(conditional.WIDTH + 1)
    np.savez(new / "values.npz", **fields)
    assert "conditional_weights" in joint_catalog.readouts(new / "values.npz")[1]
    with pytest.raises(ValueError, match="conditional_weights"):
        checkpoint.initialize(0, new)


def test_challengers_and_donor_preserve_their_own_readout():
    agent = replace(_parent(), conditional_weights=torch.zeros(conditional.WIDTH))
    family = lineage.Family.sample(agent, 71, 7, context_mutation=4)
    challenger = family.member(2)
    assert challenger.conditional_weights.any()
    candidate = family.with_reference(challenger, keep_parent=True)
    assert torch.equal(candidate.member(0).conditional_weights, challenger.conditional_weights)
    assert torch.equal(candidate.member(1).conditional_weights, agent.conditional_weights)
    expanded, _ = candidate.broadcast(2, 2)
    assert torch.equal(expanded.conditional_weights, candidate.conditional.repeat(2, 1).repeat_interleave(2, dim=0))
    shared = climate._decision_readouts(challenger, 4)
    assert torch.equal(shared.conditional_weights, challenger.conditional_weights.repeat(4, 1))


def test_focused_draws_can_touch_every_output_in_each_state():
    parent = _parent()
    rng = np.random.default_rng(182)
    seen = np.zeros(conditional.WIDTH, dtype=bool)
    for _ in range(512):
        shift = np.zeros(conditional.WIDTH, dtype=np.float32)
        variation.draw(parent.policy.layout, np.zeros_like(parent.weights), None, None, rng, 4, choices=shift)
        if shift.any():
            assert (shift.reshape(2, -1) != 0).any(1).sum() == 1
        seen |= shift != 0
    assert seen.all()


def test_redraw_can_overcome_a_large_direction_gap_and_keeps_inventory_and_sensory_effects():
    count = 30
    obs = _senses(count)
    weights = torch.randn(conditional.WIDTH, generator=torch.Generator().manual_seed(231))
    base = torch.linspace(-25, 25, len(AIMS))
    before, aim = conditional.project(weights, obs)
    rows = weights.view(2, -1)[:, conditional.FEATURES + KINDS : conditional.FEATURES + KINDS + len(AIMS)]
    inherited = rows.mean(0).clone()
    sample = torch.arange(len(AIMS)).neg().float()
    conditional.redraw_aim(weights, base, 0, sample)
    after, changed = conditional.project(weights, obs)
    assert torch.equal(before, after)
    assert torch.equal(aim[:, len(AIMS) :], changed[:, len(AIMS) :])
    torch.testing.assert_close(base + rows.mean(0), sample)
    actual = changed[:, : len(AIMS)] - aim[:, : len(AIMS)]
    torch.testing.assert_close(actual, (sample - base - inherited).expand_as(actual))


def test_aim_children_draw_one_verb_each_and_leave_other_siblings_untouched(tmp_path):
    old = tmp_path / "old"
    checkpoint.save(old, _parent(), 0)
    flags = ["--start", str(old), "--out", str(tmp_path / "next"), "--children", "8", "--wiring-edits", "2"]
    args = seasonal.parse_args([*flags, "--aim-mutations", "2"])
    parent = seasonal._founder(args)
    assert not parent.conditional_weights.any()
    group = lineage.Family.sample(parent, 182, 9, context_mutation=1.8)
    original = group.conditional.clone()
    action = group.action.clone()
    seen = set()
    for seed in range(24):
        variation.vary_aim(group, seed, 2)
        for i in (4, 6):
            assert torch.equal(group.action[i], group.action[0])
            delta = (group.conditional[i] - group.conditional[0]).reshape(2, -1)
            part = delta[:, conditional.FEATURES + KINDS : conditional.FEATURES + conditional.OUTPUTS]
            assert delta.count_nonzero() == part.count_nonzero()
            verbs = torch.where(part[0].reshape(-1, len(AIMS)).any(-1))[0].tolist()
            assert len(verbs) == 1
            seen.update(verbs)
    assert seen == set(range(KINDS - 1))
    for i in (0, 1, 2, 3, 5, 7, 8):
        assert torch.equal(group.action[i], action[i])
        assert torch.equal(group.conditional[i], original[i])
    for bad in ("-1", "3"):
        with pytest.raises(SystemExit):
            seasonal.parse_args([*flags, "--aim-mutations", bad])


def test_aim_mutations_preserve_wiring_slots_and_repeat_for_the_same_seed(tmp_path):
    old = tmp_path / "old"
    checkpoint.save(old, _parent(), 0)
    argv = ["--start", str(old), "--out", str(tmp_path / "next"), "--children", "8", "--wiring-edits", "2"]
    args = seasonal.parse_args([*argv, "--aim-mutations", "2"])
    parent = seasonal._founder(args)
    archive = diversity.Archive()
    sample, _, _ = seasonal._offspring(parent, archive, 1, np.random.default_rng(5), args)
    repeat, _, _ = seasonal._offspring(parent, archive, 1, np.random.default_rng(5), args)
    assert torch.equal(sample.conditional, repeat.conditional)
    assert not sample.conditional[[0, 7, 8]].any()
    for i in (4, 6):
        assert sample.conditional[i].any()
        assert torch.equal(sample.action[i], sample.action[0])
        assert all(torch.equal(t[i], t[0]) for t in sample.brains.values())
    with pytest.raises(SystemExit):
        seasonal.parse_args([*argv, "--aim-mutations", "2", "--fresh-archive"])


def test_zero_scale_and_duplicate_readouts():
    shift = np.zeros(conditional.WIDTH, dtype=np.float32)
    conditional.perturb(shift, np.random.default_rng(73), 0)
    assert not shift.any()
    obs = _senses(2)
    weights = torch.linspace(-1, 1, conditional.WIDTH)
    paired = conditional.project(weights, obs)
    repeated = SimpleNamespace(scalar=obs.scalar.repeat(7, 1), spatial=obs.spatial.repeat(7, 1, 1))
    rows = conditional.project(weights.repeat(14, 1), repeated)
    for field, single in zip(rows, paired, strict=True):
        assert torch.equal(field, single.repeat(7, 1))
