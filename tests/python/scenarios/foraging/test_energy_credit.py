"""Check current and delayed energy plasticity on independent bodies, policy batches and checkpoint replay."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    credit,
    lineage,
    rollout,
    search,
    seasonal,
    steering,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.stage_common import world_sequence
from evolutionary_neural_networks.viewer import joint_catalog


@pytest.fixture
def life():
    agent = checkpoint.initialize(55)
    env = climate.Trial(climate.Climate(16), years=1, habitat="wind_plain").ecosystem()
    state, _, _, config = next(env.worlds(agent, world_sequence(17, 1)))
    return state.bodies, config.body, credit.initial(agent.weights, mode="energy")


def _step(history, rule, cfg, before, after, motion=3, tool=1, air=None, following=None):
    choice = torch.tensor([motion, tool, 0]).expand(1, 2, 3)
    reward = after.energy - before.energy
    return credit.learn(history, rule, choice, before, after, reward, cfg, air, following)


def test_current_energy_reaches_motor_and_tool_and_later_energy_reaches_retained_choices(life):
    body, cfg, rule = life
    state = credit.start(body.energy, rule)
    assert not any(x.any() for x in state)
    exchange = body.replace(inv_has=torch.ones_like(body.inv_has))
    place = 2 * len(AIMS) + 1
    pickup = len(AIMS) + 1
    prior = _step(state, rule, cfg, body, exchange, 2, pickup)
    after = body.replace(energy=body.energy + torch.tensor([[0.0625, 0.0]]))
    updated = _step(prior, rule, cfg, exchange, after, 7, place)
    scale = rule[4].exp()
    change = rule[0].sigmoid() * torch.tanh(0.0625 / scale)
    net = credit.DISCOUNT * rule[1].sigmoid() * change
    motion, tools = credit.scores(updated, exchange, cfg)
    torch.testing.assert_close(motion[0, 7], change.tanh() * rule[5].exp())
    torch.testing.assert_close(tools[0, place], motion[0, 7])
    motion, tools = credit.scores(updated, body, cfg)
    torch.testing.assert_close(tools[0, pickup], net.tanh() * rule[5].exp())
    torch.testing.assert_close(motion[0, 2], tools[0, pickup])
    assert not motion[1].any() and not tools[1].any()
    assert not prior.preference.any() and not state.eligibility.any()


def test_a_smaller_cost_is_positive_surprise_even_after_a_large_gain(life):
    body, cfg, rule = life
    state = credit.start(body.energy, rule)
    for _ in range(32):
        following = body.replace(energy=body.energy - 0.75)
        state = _step(state, rule, cfg, body, following)
        body = following
    expensive = body.replace(energy=body.energy - 0.875)
    cheaper = body.replace(energy=body.energy - 0.625)
    assert (_step(state, rule, cfg, body, expensive).modulation < 0).all()
    assert (_step(state, rule, cfg, body, cheaper).modulation > 0).all()
    meal = body.replace(energy=body.energy + 70)
    fed = _step(state, rule, cfg, body, meal)
    assert (fed.modulation > 0).all()
    assert (fed.baseline - state.baseline < 0.1).all()
    cheaper = meal.replace(energy=meal.energy - 0.625)
    assert (_step(fed, rule, cfg, meal, cheaper).modulation > 0).all()


def test_context_uses_perceived_air_at_decision_and_does_not_reward_wind_or_warmth(life):
    body, cfg, rule = life
    state = credit.start(body.energy, rule)
    air = torch.tensor([[[9.0, 0.0, 9.0], [-9.0, 0.0, 9.0]]])
    reversed_air = air.flip(1)
    warmer = body.replace(body_temp=body.body_temp + 5, health=body.health - 1)
    before = _step(state, rule, cfg, body, warmer, air=air, following=reversed_air)
    assert not before.modulation.any()
    assert not before.preference.any()
    gain = warmer.replace(energy=body.energy + 0.125)
    learned = _step(state, rule, cfg, body, gain, air=air, following=reversed_air)
    forward, _ = credit.scores(learned, body, cfg, air)
    backward, _ = credit.scores(learned, body, cfg, reversed_air)
    assert (forward[:, 3] > backward[:, 3]).all()


def test_an_empty_hand_and_a_dead_body_leave_no_placement_trace(life):
    body, cfg, rule = life
    state = credit.start(body.energy, rule)
    place = 2 * len(AIMS) + 1
    missed = _step(state, rule, cfg, body, body, 1, place)
    assert not missed.eligibility[:, credit.MOTORS + place].any()
    dead = body.replace(energy=body.energy - 1, alive=torch.zeros_like(body.alive))
    end = _step(missed, rule, cfg, body, dead, 0, place)
    assert not end.eligibility.any()
    assert credit.scores(end, body, cfg)[0][:, 1].lt(0).all()
    frozen = _step(end, rule, cfg, dead, dead)
    assert all(torch.equal(a, b) for a, b in zip(frozen, end, strict=True))


def test_transfer_changes_the_rule_only_on_request_and_replays_a_mutant(tmp_path):
    argv = ["--start", "source", "--out", "destination"]
    assert seasonal.parse_args(argv).credit_mode == "inherit"
    assert seasonal.parse_args([*argv, "--credit-mode", "energy"]).credit_mode == "energy"
    agent = checkpoint.initialize(20)
    agent = replace(
        agent,
        voice=Voice(torch.zeros(WIDTH)),
        lifetime_rate=0.5,
        feedback=torch.zeros(search.BASE - WIDTH),
        steering=torch.zeros(steering.WIDTH),
        wind_weights=torch.zeros(wind.width(agent.brain.config.projection_width)),
        credit_rule=credit.initial(agent.weights, mode="energy"),
    )
    family = lineage.Family.sample(agent, 111, 2)
    trial = climate.Trial(climate.Climate(8), years=2, habitat="wind_plain")
    directory = tmp_path / "child"
    checkpoint.save(directory, family.member(1), 12)
    child = checkpoint.initialize(23, directory)
    assert joint_catalog.readouts(directory / "values.npz")[1] is None
    assert not torch.equal(child.credit_rule, agent.credit_rule)
    assert torch.equal(child.credit_rule, family.member(1).credit_rule)
    state, seeds, chem, _ = next(trial.ecosystem().worlds(child, world_sequence(45, 2)))
    newborn, _ = rollout.begin(state, seeds, child, chem, 16, 0)
    assert not any(t.any() for t in newborn.brain_carry["action_credit"])
    batch = lineage.simulate(family, trial, 45, 2, detail=False, record=True)
    separate = climate.collect(child, trial, 45, 2, detail=False, record=True)
    for field in ("track", "actions", "heat", "pose", "edits"):
        np.testing.assert_array_equal(batch[field][:, 1], separate[field])
    track = separate["track"]
    np.testing.assert_array_equal(track[..., 14], (track[..., 9] - track[..., 3]) * track[..., 5])
