"""Check that focused variation reaches all controls and preserves ordinary siblings and reference rows."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.brains.io import CAMERA_INPUTS
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    credit,
    diversity,
    lineage,
    policy,
    search,
    seasonal,
    steering,
    thermogenesis,
    variation,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.agents import SCALAR_INPUTS
from evolutionary_neural_networks.tensors import tree_leaves


def _parent(continuous, heated=False):
    agent = checkpoint.initialize(37)
    return replace(
        agent,
        lifetime_rate=0.56,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(agent.weights),
        steering=torch.zeros(steering.WIDTH) if continuous else None,
        heat_weights=torch.zeros(thermogenesis.width(agent.brain.m)) if heated else None,
        wind_weights=torch.zeros(wind.width(agent.policy.layout.projected)) if continuous else None,
    )


def _rows(family):
    return [*tree_leaves(family.brains), family.values, family.rates, family.credit_rules]


def _controls(family):
    return [x for x in (family.action, family.motors, family.wind, family.heating) if x is not None]


@pytest.mark.parametrize(("continuous", "heated"), [(False, False), (True, False), (False, True), (True, True)])
def test_variation_preserves_parent_and_ordinary_draws(continuous, heated):
    agent = _parent(continuous, heated)
    ordinary = lineage.Family.sample(agent, 159, 5)
    mixed = lineage.Family.sample(agent, 159, 5, context_mutation=4)
    repeat = lineage.Family.sample(agent, 159, 5, context_mutation=4)
    for a, b in zip(_rows(ordinary), _rows(mixed), strict=True):
        assert torch.equal(a[::2], b[::2])
        assert torch.equal(a[:1].expand_as(b[1::2]), b[1::2])
    changed = torch.zeros(2, dtype=torch.long)
    for a, b, c in zip(_controls(ordinary), _controls(mixed), _controls(repeat), strict=True):
        assert torch.equal(b, c)
        assert torch.equal(a[::2], b[::2])
        changed += (b[1::2] != a[:1]).any(-1)
    assert changed.tolist() == [1, 1]
    assert torch.equal(mixed.member(0).weights, agent.weights)


def test_all_readout_directions_and_body_sensors_are_reachable():
    layout = policy.Layout(8, CAMERA_INPUTS + SCALAR_INPUTS + 12)
    size = 512
    action = np.zeros((size, layout.size), dtype=np.float32)
    motors = np.zeros((size, steering.WIDTH), dtype=np.float32)
    air = np.zeros((size, wind.width(layout.projected)), dtype=np.float32)
    heat = np.zeros((size, thermogenesis.width(8)), dtype=np.float32)
    rng = np.random.default_rng(51)
    for row, controls, flow, effort in zip(action, motors, air, heat, strict=True):
        variation.draw(layout, row, controls, flow, rng, 4, heating=effort)
    assert not action[:, : layout.projected].any()
    motion, tools = np.split(action[:, layout.projected :], [policy.MOTOR * layout.shared], axis=1)
    motion = motion.reshape(size, policy.MOTOR, layout.shared)
    tools = tools.reshape(size, policy.VERBS, layout.tool)
    controls = motors.reshape(size, steering.CONTROLS, steering.FEATURES)
    flow = air.reshape(size, -1, len(wind.CHANNELS))

    def both_signs(block):
        assert (block.max(axis=0) > 0).all() and (block.min(axis=0) < 0).all()

    for block in (motion, tools[:, :, : layout.shared], controls):
        both_signs(block[:, :, -1])
        both_signs(block[:, :, CAMERA_INPUTS : CAMERA_INPUTS + SCALAR_INPUTS])
    both_signs(tools[:, :, layout.shared : layout.shared + len(AIMS)])
    bias = tools[:, :, layout.shared - 1]
    # Each alternative, including the fixed zero, can have the largest or smallest relative offset.
    scores = np.column_stack((np.zeros(size), bias))[bias.any(axis=1)]
    assert set(scores.argmax(1)) == set(scores.argmin(1)) == set(range(policy.VERBS + 1))
    both_signs(heat)
    both_signs(flow[:, layout.projected :])
    assert not flow[:, : layout.projected].any()
    assert not tools[:, :, -policy.LOCAL :].any()


def test_context_mutation_is_optional_and_keeps_the_donor_for_a_fresh_check():
    base = "--start a --out b --children 3 --fresh-archive".split()
    assert seasonal.parse_args(base).context_mutation == 0
    assert seasonal.parse_args([*base, "--context-mutation", "2"]).context_mutation == 2
    with pytest.raises(SystemExit):
        seasonal.parse_args([*base, "--context-mutation", "nan"])
    args = seasonal.parse_args([*base, "--context-mutation"])
    parent = _parent(True, True)
    initial = lineage.Family.sample(parent, 19, 2)
    archive = diversity.Archive()
    key = (0, 1, 0)
    archive.refresh(initial, 1, [key, key], np.array([[10.0, 11.0], [10.0, 11.0]]))
    donor = archive.entries[key].agent
    group, seed, _ = seasonal._offspring(parent, archive, 2, np.random.default_rng(3), args)
    expected = lineage.Family.sample(donor, seed, 4, context_mutation=4)
    assert torch.equal(group.member(0).weights, parent.weights)
    for a, b in zip(_controls(group), _controls(expected), strict=True):
        assert torch.equal(a[1:], b[:-1])
