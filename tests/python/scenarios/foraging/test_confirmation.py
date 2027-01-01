"""Keep nomination maps out of promotion decisions and retain both learning policies between batches."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    confirmation,
    continual,
    credit,
    diversity,
    lineage,
    seasonal,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice


def _agent():
    agent = checkpoint.initialize(281)
    return replace(
        agent,
        voice=Voice(torch.zeros(WIDTH)),
        lifetime_rate=0.6,
        credit_rule=credit.initial(agent.weights, "energy"),
        steering=torch.zeros(steering.WIDTH),
    )


def _args(*tokens):
    return seasonal.parse_args(["--start", "s", "--out", "o", "--children", "6", *tokens])


def _nominate(family, contest, index=1):
    scores = np.zeros((4, len(family.action)))
    scores[:, index] = 100
    proposal, _ = diversity.paired_winner(scores, 1)
    winner, row = contest.decide(family, 1, scores, proposal)
    assert winner == 0 and row == {"event": "nominated", "proposal": index}


@pytest.mark.parametrize(
    ("gains", "margin", "expected"),
    [
        ([-1, -1, -1, -1], 0, False),
        ([0, 0, 0, 0], 0, False),
        ([50, -1, -1, -1], 0, False),
        ([2, 2, -1, -1], 0, False),
        ([1, 1, 1, -2], 2, False),
        ([1, 1, 1, -2], 0, True),
        ([3, 3, 3, 3], 2, True),
    ],
)
def test_promotion_uses_only_a_fixed_window_of_later_batches(gains, margin, expected):
    family = lineage.Family.sample(_agent(), 271, 4)
    contest = confirmation.Contest(4, margin)
    _nominate(family, contest)
    for g, gain in enumerate(gains, 2):
        current = contest.prepare(family, donor=False, wiring_edits=0)
        # A different child wins the screen on every check. It cannot jump the queue.
        reserve = np.array([[20, 100, 20 + gain, 0]] * 4)
        winner, row = contest.decide(current, g, reserve, 1)
        assert row["batches"] == g - 1 and row["maps"] == 4 * (g - 1)
        if g < 5:
            assert row["event"] == "checking" and winner == 0
    assert row["event"] == ("promoted" if expected else "rejected")
    assert winner == (2 if expected else 0)
    assert row["gain"] == np.mean(gains)
    assert row["standard_error"] == pytest.approx(np.repeat(gains, 4).std(ddof=1) / 4)
    assert contest.pending is None
    assert contest.decide(family, 6, reserve, 0) == (0, {"event": "none", "proposal": 0})


def test_pairing_and_noise_are_computed_within_each_environment():
    family = lineage.Family.sample(_agent(), 271, 3)
    contest = confirmation.Contest(2, 2)
    _nominate(family, contest)
    for g in (2, 3):
        current = contest.prepare(family, donor=False, wiring_edits=0)
        scores = np.array([[[1, 40, 11], [70, 40, 80]], [[11, 0, 6], [90, 80, 85]]])
        winner, row = contest.decide(current, g, scores, 1)
    assert winner == 2
    assert row["maps"] == 8 and row["gain"] == 2.5 and row["standard_error"] == 0


def test_the_nominee_follows_its_own_weights_around_donor_and_wiring_slots():
    agent = _agent()
    family = lineage.Family.sample(agent, 29, 7, mut_add_neuron=1, mut_del_neuron=0)
    archive = diversity.Archive({(0,): diversity.Elite(family.member(3), 1, 3, 33)})
    args = _args("--continual", "--wiring-edits", "4", "--context-mutation")
    contest = confirmation.Contest(2, 2)
    _nominate(family, contest, 5)
    expected = family.member(5)
    for g in (2, 3):
        params = agent, archive, g
        baseline, _, donor = seasonal._offspring(*params, np.random.default_rng(12), args)
        current, _, source = seasonal._offspring(*params, np.random.default_rng(12), args, contest=contest)
        slot = 3 if g == 2 else 2
        assert source == donor and contest.pending.slot == slot
        for name, values in vars(current).items():
            if torch.is_tensor(values):
                keep = torch.arange(len(values)) != slot
                assert torch.equal(values[keep], getattr(baseline, name)[keep])
        actual = current.member(slot)
        assert torch.equal(actual.weights, expected.weights)
        assert torch.equal(actual.steering, expected.steering)
        for name, values in expected.genome.items():
            assert torch.equal(values, actual.genome[name])
        outcome = np.zeros((2, 7))
        outcome[:, slot] = 1
        winner, _ = contest.decide(current, g, outcome, slot)
        step = continual.Change(torch.full((continual.COMMON.size,), 0.1), torch.ones(steering.WIDTH), 7, 7)
        contest.learn(step)
        expected = step.agent(expected)
    assert winner == 2


def test_cli_reserves_the_only_child_and_learns_from_validation_while_confirming(tmp_path, monkeypatch):
    start, out = tmp_path / "start", tmp_path / "out"
    checkpoint.save(start, _agent(), 0)
    args = _args(
        "--continual",
        "--start",
        str(start),
        "--out",
        str(out),
        "--generations",
        "3",
        "--every",
        "1",
        "--worlds",
        "2",
        "--children",
        "1",
        "--period",
        "8",
        "--years",
        "1",
        "--validation",
        "2",
        "--holdout",
        "2",
        "--confirmation-batches",
        "2",
    )
    seen, expected = [], []
    simulate = lineage.simulate
    finish = continual.Batch.finish

    def observe(group, *args, **kwargs):
        seen.append(group.member(1))
        return simulate(group, *args, **kwargs)

    def changes(batch):
        update = finish(batch)
        expected.append(update.scaled((len(expected) + 1) ** -0.5))
        return update

    monkeypatch.setattr(lineage, "simulate", observe)
    monkeypatch.setattr(continual.Batch, "finish", changes)
    monkeypatch.setattr(diversity, "paired_winner", lambda scores, margin: (1, np.array([0, 1])))
    seasonal.fit(args, [])
    rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert [row["winner"] for row in rows[:2]] == [0, 0]
    assert rows[1]["source"] is None and rows[2]["confirmation"]["maps"] == 4
    # The nominee learns from all training bodies and the incumbent's intervening validation bodies.
    for g in (1, 2):
        trained = expected[2 * g - 1].agent(seen[g - 1])
        updated = expected[2 * g].agent(trained)
        assert torch.equal(seen[g].weights, updated.weights)
        assert torch.equal(seen[g].steering, updated.steering)


def test_confirmation_is_optional_and_rejects_invalid_configuration():
    regular = _args()
    assert regular.confirmation_batches == 0 and regular.consolidation == "constant"
    active = _args("--continual")
    assert active.confirmation_batches == 4 and active.confirmation_margin == 2
    assert active.consolidation == "inverse-sqrt"
    previous = _args("--continual", "--confirmation-batches", "0", "--consolidation", "constant")
    assert previous.confirmation_batches == 0 and previous.consolidation == "constant"
    for invalid in (
        "--confirmation-batches 3",
        "--consolidation inverse-sqrt",
        "--continual --confirmation-batches 1",
        "--continual --confirmation-batches -1",
        "--continual --confirmation-margin nan",
        "--continual --confirmation-margin -1",
    ):
        with pytest.raises(SystemExit):
            _args(*invalid.split())
