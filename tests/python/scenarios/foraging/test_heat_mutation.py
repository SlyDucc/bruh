"""Check sparse heat redraws, controls inherited intact, and input collection without a mobility head."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    credit,
    diversity,
    lineage,
    mobility,
    search,
    seasonal,
    steering,
    thermogenesis,
    variation,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.tensors import tree_leaves


def _parent(moving):
    base = checkpoint.initialize(37)
    return replace(
        base,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(base.weights),
        steering=torch.zeros(steering.WIDTH),
        heat_weights=torch.full((thermogenesis.width(base.brain.m),), 9.0),
        wind_weights=torch.zeros(wind.width(base.policy.layout.projected)),
        mobility_weights=torch.zeros(mobility.WIDTH) if moving else None,
    )


def _params(group):
    return [
        *tree_leaves(group.brains),
        group.action,
        group.values,
        group.rates,
        group.credit_rules,
        group.motors,
        group.wind,
        group.mobility,
    ]


def _sample():
    sample = np.random.default_rng(81).normal(size=(256, mobility.WIDTH)).astype(np.float32)
    sample[:, 0] = 1
    return sample


def test_new_response_samples_both_directions_of_every_varying_input():
    rows = _sample()
    rng = np.random.default_rng(531)
    draws = np.stack([variation.heat_response(rows, rng) for _ in range(256)])
    assert (draws[:, 1:].min(0) < 0).all() and (draws[:, 1:].max(0) > 0).all()
    assert set(np.count_nonzero(draws[:, 1:], axis=1)) == {1, 2}
    scores = rows @ draws.T
    assert (scores.min(0) < 0.5).all() and (scores.max(0) > 0.5).all()
    assert variation.heat_response(rows[:1], rng) is None


def test_calibration_tracks_sensor_units_and_handles_an_uncommon_binary_observation():
    rows = np.ones((256, mobility.WIDTH), np.float32)
    rows[:, 5] = np.linspace(0, 1, len(rows))
    scaled = rows.copy()
    scaled[:, 5] = rows[:, 5] * 8 + 3
    a = variation.heat_response(rows, np.random.default_rng(7))
    b = variation.heat_response(scaled, np.random.default_rng(7))
    np.testing.assert_allclose(rows @ a, scaled @ b, atol=1e-6)
    rows[1:, 5] = 1
    a = variation.heat_response(rows, np.random.default_rng(7))
    assert np.isfinite(a).all() and np.ptp(rows @ a) > 0.1


def test_capture_without_a_mobility_head_supplies_the_same_inputs_and_no_speed_gain():
    energy = torch.tensor([[90.0, 75.0]])
    body = SimpleNamespace(
        energy=energy,
        health=energy,
        body_temp=energy / 5,
        grounded=energy > 80,
        inv_has=(energy < 80).unsqueeze(-1),
    )
    carry = {"wind": torch.tensor([[[1.0, -2.0, 3.0], [2.0, 0.0, 2.0]]])}
    state = SimpleNamespace(bodies=body, brain_carry=carry, last_reward_delta=energy / 100)
    cfg = SimpleNamespace(max_energy=150, max_health=100, initial_temp=20)
    gain, rows = mobility.read(state, None, cfg)
    _, old = mobility.read(state, torch.zeros(mobility.WIDTH), cfg)
    assert gain is None and torch.equal(rows, old)


@pytest.mark.parametrize(("moving", "scale"), [(False, 0), (False, 2), (True, 0), (True, 2)])
def test_heat_draw_keeps_other_controls_and_siblings_and_the_same_seed(moving, scale):
    argv = f"--start a --out b --children 6 --max-active 0.15 --context-mutation {scale}".split()
    if moving:
        argv.append("--mobility-gain")
    parent = _parent(moving)
    archive = diversity.Archive()

    def offspring(flags, rows):
        args = seasonal.parse_args([*argv, *flags])
        group, seed, _ = seasonal._offspring(parent, archive, 3, np.random.default_rng(22), args, observations=rows)
        return group, seed

    ordinary, seed = offspring([], _sample())
    mixed, key = offspring(["--heat-mutation"], _sample())
    empty, _ = offspring(["--heat-mutation"], None)
    plain, _ = offspring([], None)
    repeated, _ = offspring(["--heat-mutation"], _sample())
    assert key == seed
    assert torch.equal(plain.heating, empty.heating)
    assert torch.equal(mixed.heating, repeated.heating)
    slot = 3 if moving else 1
    keep = torch.arange(len(mixed.heating)) != slot
    assert torch.equal(mixed.heating[keep], ordinary.heating[keep])
    assert 1 <= mixed.heating[slot, 1:].count_nonzero() <= 2
    assert mixed.heating[slot, mobility.WIDTH :].eq(0).all()
    for a, b in zip(_params(mixed), _params(ordinary), strict=True):
        if a is not None:
            assert torch.equal(a[slot], a[0])
            assert torch.equal(a[keep], b[keep])


def test_calibrated_child_follows_the_fresh_archive_donor_and_round_trips(tmp_path):
    base = "--start a --out b --children 4 --fresh-archive".split()
    assert not seasonal.parse_args(base).heat_mutation
    with pytest.raises(SystemExit):
        seasonal.parse_args([*base, "--heat-mutation"])
    args = seasonal.parse_args([*base, "--max-active", ".15", "--heat-mutation", "--mobility-gain"])
    parent = _parent(True)
    initial = lineage.Family.sample(parent, 116, 2)
    archive = diversity.Archive()
    key = (0, 1, 0)
    archive.refresh(initial, 1, [key, key], np.array([[10.0, 11.0], [10.0, 11.0]]))
    donor = archive.entries[key].agent
    group, _, _ = seasonal._offspring(parent, archive, 2, np.random.default_rng(5), args, observations=_sample())
    assert torch.equal(group.heating[0], parent.heat_weights)
    assert torch.equal(group.heating[1], donor.heat_weights)
    for tensor in _params(group):
        if tensor is not None:
            assert torch.equal(tensor[4], tensor[1])
    checkpoint.save(tmp_path / "child", group.member(4), 2)
    child = checkpoint.initialize(0, tmp_path / "child")
    assert torch.equal(child.heat_weights, group.heating[4])
    assert child.heat_weights.ne(0).sum() <= 3


def test_small_family_shares_one_slot_and_leaves_the_donor_recheck_in_place():
    group = lineage.Family.sample(_parent(True), 17, 3, observations=_sample())
    initial_heat, initial_gain = group.heating.clone(), group.mobility.clone()
    choices = set()
    variation.calibrate_heat(group, _sample(), 9, mobility_draw=True, children=0)
    assert torch.equal(group.heating, initial_heat) and torch.equal(group.mobility, initial_gain)
    for key in range(24):
        group.heating.copy_(initial_heat)
        group.mobility.copy_(initial_gain)
        variation.calibrate_heat(group, _sample(), key, mobility_draw=True, children=2)
        assert torch.equal(group.heating[::2], initial_heat[::2])
        assert torch.equal(group.mobility[::2], initial_gain[::2])
        choices.add(
            (torch.equal(group.heating[1], group.heating[0]), torch.equal(group.mobility[1], group.mobility[0]))
        )
    assert choices == {(True, False), (False, True)}
