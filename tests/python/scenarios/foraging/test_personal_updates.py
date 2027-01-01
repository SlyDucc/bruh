"""Check how each candidate's own action and steering changes mix with contributions from every other life."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    continual,
    credit,
    diversity,
    lineage,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice


def _family():
    agent = checkpoint.initialize(184)
    agent = replace(
        agent,
        voice=Voice(torch.zeros(WIDTH)),
        lifetime_rate=0.6,
        credit_rule=credit.initial(agent.weights, "energy"),
        steering=torch.zeros(steering.WIDTH),
    )
    return lineage.Family.sample(agent, 29, 3, mut_add_neuron=1, mut_del_neuron=0)


def _updates(rows, *, motor=True):
    values = torch.tensor(rows, dtype=torch.float32)
    n = values.numel()
    delta = torch.zeros(n, continual.COMMON.size)
    delta[:, 0] = values.flatten()
    history = continual.History(delta, torch.zeros_like(delta), torch.ones(n, dtype=torch.int32))
    energy = torch.ones(n // 2, 2)
    carry = {"continual": history}
    if motor:
        carry["motor"] = steering.start(energy)
        carry["motor"].weights[..., 0, 0] = -values.reshape(-1, 2)
    return SimpleNamespace(brain_carry=carry, bodies=SimpleNamespace(energy=energy))


@pytest.mark.parametrize("motor", [True, False])
def test_unequal_world_batches_mix_by_body_and_both_partners_in_every_policy_count(motor):
    batch = continual.Batch(0.5)
    # The last policy is the sole source of learning. Each other policy must still change.
    batch.add(_updates([[0, 0], [0, 0], [6, 0]], motor=motor), policies=3)
    batch.add(_updates([[0, 0], [0, 0], [0, 12]] * 2, motor=motor), policies=3)
    update = batch.finish()
    assert update.bodies == update.steps == 18
    assert float(update.action[0]) == pytest.approx(30 / 18)
    for i in range(3):
        member = update.for_policy(i)
        target = 0.5 * (30 / 18) + 0.5 * (30 / 6 if i == 2 else 0)
        assert float(member.action[0]) == pytest.approx(target)
        if motor:
            assert float(member.steering[0]) == pytest.approx(-target)
        else:
            assert member.steering is None
    with pytest.raises(ValueError, match="No lives"):
        batch.finish()


def test_archive_assigns_donor_and_new_entries_their_own_slot_and_shares_with_absent_elites():
    batch = continual.Batch(0.5)
    batch.add(_updates([[1, 1], [2, 2], [6, 6]]), policies=3)
    update = batch.finish()
    agent = _family().parent
    archive = diversity.Archive(
        {
            (0,): diversity.Elite(agent, 6, 2, 8),
            (1,): diversity.Elite(agent, 2, 2, 25),
            (2,): diversity.Elite(agent, 2, 1, 4),
        }
    )
    update.archive(archive, 6, dict(generation=2, index=2))
    for entry, value in zip(archive.entries.values(), [4.5, 2.5, 3.0], strict=True):
        assert float(entry.agent.steering[0]) == -value
        assert float(entry.agent.policy.layout.split(entry.agent.weights).motor[0, 0]) == value


def test_each_policy_matches_direct_learning_plus_the_all_life_mean_on_actual_maps():
    family = _family()
    trial = climate.Trial(climate.Climate(8), years=1, explore=1.0)
    batch = continual.Batch(0.5)
    trials = [lineage.TrialBatch(trial, 8, 1), lineage.TrialBatch(trial, 15, 2)]
    data = lineage.simulate_many(family, trials, learning=batch)
    update = batch.finish()
    assert update.steps == sum(d["track"][..., 5].sum() for d in data)
    independent = []
    for index in range(3):
        for b in trials:
            climate.collect(family.member(index), trial, b.start, b.worlds, detail=False, learning=batch)
        independent.append(batch.finish())
    changed = update.family(family)
    for name in ("action", "steering"):
        individual = torch.stack([getattr(c, name) for c in independent])
        average = individual.mean(0)
        assert individual.abs().max() > 0
        torch.testing.assert_close(getattr(update, name), average)
        for i in range(3):
            result = update.for_policy(i)
            torch.testing.assert_close(getattr(result, name), (individual[i] + average) / 2)
            agent = result.agent(family.member(i))
            torch.testing.assert_close(changed.member(i).weights, agent.weights)
            torch.testing.assert_close(changed.member(i).steering, agent.steering)


def test_zero_share_preserves_the_original_reduction_and_no_share_can_drop_other_policies():
    for share in (-1.0, 1.0, float("nan")):
        with pytest.raises(ValueError, match="positive contribution"):
            continual.Batch(share)
    batch = continual.Batch()
    first = _updates([[0.13, -5.6], [3, 7], [0.42, 0.01]])
    second = _updates([[0.13, 6], [8, -24], [0.71, 0.2]] * 2)
    values = [first.brain_carry["continual"].delta, second.brain_carry["continual"].delta]
    batch.add(first, policies=3)
    batch.add(second, policies=3)
    update = batch.finish()
    expected = torch.stack([v.sum(0) for v in values]).sum(0) / 18
    assert torch.equal(update.action, expected)
    assert update.for_policy(2) is update
