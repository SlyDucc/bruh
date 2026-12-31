"""Check opt-in speed control, unchanged steering transfer, training-only sampling and inherited gain draws."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    credit,
    lineage,
    mobility,
    search,
    seasonal,
    steering,
    thermogenesis,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS
from evolutionary_neural_networks.sim_adapter.fields import POSE_WIDTH
from evolutionary_neural_networks.tensors import tree_leaves


def _parent():
    agent = checkpoint.initialize(37)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(agent.weights),
        steering=torch.linspace(-0.5, 0.5, steering.WIDTH),
        heat_weights=torch.zeros(thermogenesis.width(agent.brain.m)),
        wind_weights=torch.zeros(wind.width(agent.policy.layout.projected)),
    )


def test_gain_scales_translation_and_credit_without_changing_effort_aim_or_turn():
    shape = (1, 3)
    obs = SimpleNamespace(camera=torch.zeros(*shape, CAMERA_INPUTS), scalar=torch.zeros(*shape, SCALAR_INPUTS))
    commands = torch.zeros(*shape, 13)
    commands[..., 1] = commands[..., 3] = commands[..., 11] = 1
    original = (
        torch.linspace(-0.75, 0.75, steering.WIDTH),
        steering.start(torch.zeros(shape)),
        obs,
        torch.zeros(*shape, POSE_WIDTH),
        commands,
        randomness.key(17).expand(*shape, 2),
        1.0,
        torch.ones(shape, dtype=torch.bool),
    )
    baseline, old = steering.correct(*original)
    gain = torch.tensor([[0.0, 0.5, 1.0]])
    current, new = steering.correct(*original, gain=gain)
    assert torch.equal(current[..., 1:3], baseline[..., 1:3] * gain[..., None])
    assert torch.equal(current[..., 3], baseline[..., 3] * (gain > 0))
    assert torch.equal(current[..., 0], baseline[..., 0])
    assert torch.equal(current[..., 4:], baseline[..., 4:])
    assert old.eligibility[..., 1:4, :].any()
    assert torch.equal(new.eligibility[..., 1:3, :], old.eligibility[..., 1:3, :] * gain[..., None, None])
    assert torch.equal(new.eligibility[..., 3, :], old.eligibility[..., 3, :] * (gain > 0)[..., None])
    assert torch.equal(new.eligibility[..., 4:, :], old.eligibility[..., 4:, :])


def test_partial_speed_keeps_the_chosen_jump_height_and_a_full_stop_suppresses_it():
    controls = torch.ones(1, 3, steering.CONTROLS)
    controls[..., 2] = 0
    controls[0, 2, 3] = 0.25
    slow = steering._mobility(controls, torch.tensor([[0.0, 0.5, 0.5]]))
    assert slow[0, :, 1].tolist() == [0.0, 0.5, 0.5]
    assert slow[0, :, 3].tolist() == [0.0, 1.0, 0.25]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_old_controller_is_unchanged_and_newborns_can_stop_on_each_device(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    source = tmp_path / "parent"
    checkpoint.save(source, _parent(), 0)
    argv = ["--start", str(source), "--out", str(tmp_path / "run")]
    trial = climate.Trial(climate.Climate(8, max_active=0.2), years=1, habitat="wind_plain")
    with torch.no_grad(), torch.device(device):
        parent = seasonal._founder(seasonal.parse_args(argv))
        assert parent.mobility_weights is None
        same = seasonal._founder(seasonal.parse_args([*argv, "--mobility-gain"]))
        assert same.mobility_weights.eq(0).all()
        old = climate.collect(parent, trial, 4201, 2, record=True)
        new = climate.collect(same, trial, 4201, 2, record=True)
        assert "mobility" not in new
        for key in ("actions", "track", "edits", "target", "pose", "heating"):
            np.testing.assert_array_equal(old[key], new[key])
        family = lineage.Family.sample(same, 311, 2)
        family.mobility[1].zero_()
        family.mobility[1, 0] = -1
        family.heating[1].zero_()
        family.heating[1, 0] = 0.5
        data = lineage.simulate(family, trial, 4201, 2, record=True)
        assert np.any(data["actions"][:, 0, ..., 1:4])
        assert not np.any(data["actions"][:, 1, ..., 1:4])
        assert np.all(data["heating"][:, 1, ..., 0] == 0.5)
        assert data["mobility"].shape == (2, 2, 8, 2, mobility.WIDTH)
        np.testing.assert_array_equal(data["track"][..., 14], data["track"][..., 9] - data["track"][..., 3])
        checkpoint.save(tmp_path / "stopped", family.member(1), 1)
        child = checkpoint.initialize(0, tmp_path / "stopped")
        assert torch.equal(child.mobility_weights, family.mobility[1])
        assert torch.equal(child.heat_weights, family.heating[1])


def test_fresh_sampling_excludes_dead_states_and_the_archive_panel_and_scales_by_observed_spread():
    sample = mobility.Sample()
    inputs = np.zeros((3, 2, 100, 2, mobility.WIDTH), dtype=np.float32)
    inputs[..., 0] = 1
    inputs[..., 1] = np.linspace(0, 1, 100)[:, None]
    alive = np.ones(inputs.shape[:-1], dtype=bool)
    alive[0, :, 3:8] = False
    inputs[~alive] = -12
    inputs[2] = 27
    sample.refresh(inputs, alive, 2, 38)
    assert sample.rows.shape == (256, mobility.WIDTH)
    assert np.all(sample.rows[:, 0] == 1)
    first = mobility.perturb(sample.rows, np.random.default_rng(84))
    wider = sample.rows.copy()
    wider[:, 1] *= 8
    second = mobility.perturb(wider, np.random.default_rng(84))
    np.testing.assert_allclose(wider @ second, sample.rows @ first)
    assert first[1] != 0
    assert (sample.rows @ first < 0).any() and (sample.rows @ first >= 0).any()
    sample.refresh(inputs, np.zeros_like(alive), 2, 38)
    assert sample.rows is None


@pytest.mark.parametrize("scale", [0, 2])
def test_isolated_mobility_draw_leaves_the_parent_and_other_genome_mutations_intact(scale):
    agent = replace(_parent(), mobility_weights=torch.zeros(mobility.WIDTH))
    rows = np.random.default_rng(771).normal(size=(256, mobility.WIDTH)).astype(np.float32)
    rows[:, 0] = 1
    ordinary = lineage.Family.sample(agent, 121, 5)
    group = lineage.Family.sample(agent, 121, 5, context_mutation=scale, observations=rows)
    assert torch.equal(group.mobility[0], agent.mobility_weights)
    assert not torch.equal(group.mobility[1], group.mobility[0])
    assert torch.equal(group.mobility[2::2], ordinary.mobility[2::2])
    for tensor in (group.action, group.motors, group.wind, group.heating, group.values, *tree_leaves(group.brains)):
        assert torch.equal(tensor[0], tensor[1])
    donor = ordinary.member(2)
    challengers = group.with_reference(donor, keep_parent=True)
    assert torch.equal(challengers.mobility[0], donor.mobility_weights)
    assert torch.equal(challengers.mobility[1:], group.mobility[:-1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)])
def test_single_family_and_recording_use_the_same_per_body_control_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.device(device), torch.no_grad():
        base = _parent()
        agent = replace(
            base,
            mobility_weights=torch.linspace(-0.2, 0.1, mobility.WIDTH),
            heat_weights=torch.linspace(-0.4, 0.6, thermogenesis.width(base.brain.m)),
        )
        family = lineage.Family.sample(agent, 130, 1)
        trial = climate.Trial(climate.Climate(16, max_active=0.15), years=1, habitat="wind_plain")
        batch = lineage.simulate(family, trial, 190013, 3, record=True)
        recorded = climate.collect(agent, trial, 190013, 3, record=True, detail=False)
        for field in ("track", "pose", "actions", "heating", "heat", "target", "edits"):
            np.testing.assert_array_equal(batch[field][:, 0], recorded[field], err_msg=field)


@pytest.mark.parametrize("sign", [-1, 1])
def test_recenter_moves_only_the_flat_challenger_bias_and_preserves_ordinary_siblings(sign):
    rows = np.zeros((256, mobility.WIDTH), dtype=np.float32)
    rows[:, 0] = 1
    rows[:, 1] = np.linspace(0, 1, len(rows))
    weights = torch.zeros(3, mobility.WIDTH)
    weights[:, 0] = sign * 100
    weights[1, 1] = 32
    before = weights.clone()
    mobility.recenter(weights, rows, 101)
    expected = before.clone()
    expected[1, 0] = weights[1, 0]
    assert torch.equal(weights, expected)
    original = np.clip(1 + rows @ before[0].numpy(), 0, 1)
    actual = np.clip(1 + rows @ weights[1].numpy(), 0, 1)
    assert (actual == 0).any() and (actual == 1).any()
    assert ((actual > 0) & (actual < 1)).any()
    assert np.mean(actual == original) >= 0.8
    mobility.recenter(before, rows, 101)
    assert torch.equal(weights, before)


def test_recenter_keeps_responsive_parents_visible_mutations_and_constant_rows_unchanged():
    rows = np.ones((256, mobility.WIDTH), dtype=np.float32)
    rows[:, 1] = np.linspace(0, 1, len(rows))
    for biases in ((0, -0.5), (-0.5, 5), (-2, 5), (5, -3), (-3, -3)):
        weights = torch.zeros(2, mobility.WIDTH)
        weights[:, 0] = torch.tensor(biases)
        weights[:, 1] = 1
        initial = weights.clone()
        mobility.recenter(weights, rows, 9)
        assert torch.equal(weights, initial)
    weights[1, 0] = -7
    initial = weights.clone()
    for sample in (None, rows[:1], np.ones_like(rows)):
        mobility.recenter(weights, sample, 9)
        assert torch.equal(weights, initial)


def test_opt_in_recenter_applies_to_only_the_reserved_challenger():
    args = "--start a --out b --children 6 --mobility-gain".split()
    old = seasonal.parse_args(args)
    new = seasonal.parse_args([*args, "recenter"])
    assert seasonal.parse_args(args[:-1]).mobility_gain is False
    assert old.mobility_gain is True
    parent = replace(_parent(), mobility_weights=torch.zeros(mobility.WIDTH))
    parent.mobility_weights[0] = 1000
    rows = np.random.default_rng(34).normal(size=(256, mobility.WIDTH)).astype(np.float32)
    rows[:, 0] = 1
    previous, _, _ = seasonal._offspring(parent, None, 1, np.random.default_rng(1), old, observations=rows)
    current, _, _ = seasonal._offspring(parent, None, 1, np.random.default_rng(1), new, observations=rows)
    assert torch.equal(current.mobility[0], parent.mobility_weights)
    assert current.mobility[1, 0] != previous.mobility[1, 0]
    previous.mobility[1, 0] = current.mobility[1, 0]
    assert torch.equal(current.mobility, previous.mobility)
    for field in ("action", "values", "motors", "heating", "wind"):
        assert torch.equal(getattr(current, field), getattr(previous, field))
