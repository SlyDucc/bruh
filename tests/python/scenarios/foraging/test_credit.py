"""Check action-specific delayed credit in private memories, real selection and inherited rules."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, climate, credit, lineage, rollout, search
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, select
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.scenarios.foraging.weather import Climate
from evolutionary_neural_networks.scenarios.stage_common import world_sequence


def _family():
    agent = checkpoint.initialize(57)
    return replace(
        agent,
        lifetime_rate=0.66,
        voice=Voice(torch.zeros(WIDTH)),
        feedback=torch.zeros(search.BASE - WIDTH),
        credit_rule=credit.initial(agent.weights),
    )


def _start():
    env = climate.Trial(Climate(80)).ecosystem()
    state, seeds, chem, config = next(env.worlds(_family(), world_sequence(42, 1)))
    return state.bodies, config.body


def _take(history, before, after, cfg, rule, motion, tool):
    choice = torch.tensor([motion, tool, 0]).expand(1, 2, 3)
    return credit.learn(history, rule, choice, before, after, after.energy - before.energy, cfg)


def test_a_later_meal_can_select_an_earlier_move_and_placement_without_leaking_to_a_partner():
    empty, cfg = _start()
    held = empty.replace(inv_has=torch.ones_like(empty.inv_has))
    rate = credit.initial(empty.energy)
    place = 1 + 2 * len(AIMS)
    birth = credit.start(empty.energy)
    history = _take(birth, held, empty, cfg, rate, 7, place)
    for _ in range(5):
        history = _take(history, empty, empty, cfg, rate, 0, 0)
    assert not history.preference.any()
    fed = empty.replace(energy=empty.energy + torch.tensor([[40.0, 0.0]]))
    learned = _take(history, empty, fed, cfg, rate, 1, 1)
    motion, tools = credit.scores(learned, held, cfg)
    expected = (rate[-2].sigmoid() * (credit.DISCOUNT * rate[-1].sigmoid()) ** 6).tanh()
    torch.testing.assert_close(motion[0, 7], expected)
    torch.testing.assert_close(tools[0, place], expected)
    assert tools[0, place + 1] == 0 and not tools[1].any() and not motion[1].any()
    assert not birth.eligibility.any() and not birth.forecast.any()
    # These choices have a small prior disadvantage. Delayed evidence must overcome it.
    assert motion[0, 1] == tools[0, 1] == 0
    motion[:, 7] -= 0.01
    tools[:, place] -= 0.01
    motion[:, 0] -= 0.1
    tools[:, 0] -= 0.1
    joint = tools[:, None, :].expand(-1, credit.MOTORS, -1)
    choices = select(motion, joint, torch.zeros(2, 3), torch.zeros(2, 2, dtype=torch.int32), 0)
    assert choices[:, :2].tolist() == [[7, place], [1, 1]]


def test_empty_placement_gets_no_credit_and_death_closes_the_trace():
    body, cfg = _start()
    rate = credit.initial(body.energy)
    birth = credit.start(body.energy)
    place = 2 * len(AIMS) + 2
    idle = _take(birth, body, body, cfg, rate, 2, place)
    assert not idle.eligibility[:, credit.MOTORS + place].any()
    dead = body.replace(energy=body.energy - 5, alive=torch.zeros_like(body.alive))
    last = _take(idle, body, dead, cfg, rate, 1, 0)
    assert not last.eligibility.any()
    assert (credit.scores(last, body, cfg)[0][:, 2] < 0).all()
    unchanged = _take(last, dead, dead, cfg, rate, 1, 1)
    assert all(torch.equal(x, y) for x, y in zip(last, unchanged, strict=True))


def test_sensory_responses_are_inherited_without_changing_energy():
    body, cfg = _start()
    initial = credit.start(body.energy)
    cooler = body.replace(body_temp=body.body_temp - 4)
    rule = credit.initial(body.energy).repeat(2, 1)
    rule[1, 2] = 1
    previous = _take(initial, body, body, cfg, rule, 1, 2)
    history = _take(previous, body, cooler, cfg, rule, 3, 0)
    assert not history.preference[0].any()
    assert credit.scores(history, body, cfg)[0][1, 1] < 0
    assert torch.equal(body.energy, cooler.energy)


def test_credit_is_born_blank_and_only_the_learning_rule_is_inherited(tmp_path):
    agent = _family()
    family = lineage.Family.sample(agent, 331, 3)
    assert torch.equal(family.member(0).credit_rule, agent.credit_rule)
    assert not torch.equal(family.member(1).credit_rule, agent.credit_rule)
    trial = climate.Trial(Climate(12), years=1)
    packed = lineage.simulate(family, trial, 88, 2, detail=True)
    directory = tmp_path / "child"
    checkpoint.save(directory, family.member(1), 1)
    child = checkpoint.initialize(0, directory)
    assert torch.equal(child.credit_rule, family.member(1).credit_rule)
    single = climate.collect(child, trial, 88, 2)
    np.testing.assert_array_equal(packed["actions"][:, 1], single["actions"])
    np.testing.assert_array_equal(packed["track"][:, 1], single["track"])
    state, seeds, chem, _ = next(trial.ecosystem().worlds(child, world_sequence(88, 2)))
    start, _ = rollout.begin(state, seeds, child, chem, 12, 0)
    assert not any(t.any() for t in start.brain_carry["action_credit"])
    with np.load(directory / "values.npz") as saved:
        fields = dict(saved)
    np.savez(directory / "values.npz", **{**fields, "credit_rule": np.array([1.0])})
    with pytest.raises(ValueError, match="credit_rule"):
        checkpoint.initialize(0, directory)


def test_learned_scores_reach_the_policy_and_each_sibling_uses_its_own_rule():
    agent = _family()
    trial = climate.Trial(Climate(12), years=1)
    family = lineage.Family.sample(agent, 331, 2)
    strong = torch.stack((agent.credit_rule * 0, agent.credit_rule))
    seen = []

    def spy(history, rule, *rest):
        seen.append(rule)
        return learn(history, rule, *rest)

    learn = credit.learn
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(credit, "learn", spy)
        lineage.simulate(replace(family, credit_rules=strong), trial, 88, 2)
    assert all(torch.equal(rule, strong.repeat_interleave(2, 0).repeat(2, 1)) for rule in seen)

    actions = checkpoint.initialize(57).policy.actions
    for part, column, pick in ((0, slice(0, 4), 2), (1, slice(7, None), 1 + 2 * len(AIMS))):

        def favor(history, body, cfg, air, part=part, pick=pick):
            bias = [agent.weights.new_zeros(2, n) for n in (credit.MOTORS, credit.TOOLS)]
            bias[part][:, pick] = 1000
            return bias

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(credit, "scores", favor)
            forced = climate.collect(agent, trial, 88, 1)["actions"][..., column]
        choice = torch.tensor([pick, 0, 0] if part == 0 else [0, pick, 0])
        # Only random exploration, 8 percent for each choice, can override such a strong preference.
        assert (forced == actions.commands(choice)[column].numpy()).all(-1).mean() > 0.7


def test_forecast_learns_an_expected_reward_and_ignores_the_future_after_death():
    body, cfg = _start()
    rule = credit.initial(body.energy)
    fed = body.replace(energy=body.energy + 4)
    errors, history = [], credit.start(body.energy)
    for _ in range(3):
        before = history.forecast
        history = _take(history, body, fed, cfg, rule, 1, 0)
        errors.append((history.forecast - before)[0, :, 0].abs().sum())
    assert errors[0] > errors[1] > errors[2] > 0
    dead = fed.replace(alive=torch.zeros_like(fed.alive))
    last = _take(history, body, dead, cfg, rule, 1, 0)
    here = credit._body(body, cfg)
    expected = 0.1 - (here * history.forecast[..., 0]).sum(-1)
    change = (last.forecast - history.forecast)[..., 0]
    torch.testing.assert_close(change, rule[-2].sigmoid() * expected[:, None] * here)
