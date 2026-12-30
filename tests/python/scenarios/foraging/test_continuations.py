"""Require branched and uninterrupted ecosystem lives to agree across value changes and memory updates."""

from dataclasses import replace

import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize
from evolutionary_neural_networks.scenarios.foraging.continuations import experience, starts
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.tensors import tree_map


def test_continuations_keep_both_memories_and_the_food_clock():
    weights = torch.randn(3, WIDTH, generator=torch.Generator().manual_seed(7024))
    agent = replace(initialize(701), lifetime_rate=0.8, voice=Voice(weights[0]))
    env = Ecosystem(12, 5, 0.05)
    pairs = holdout_pairs(3)
    population = weights[[0, 1, 0]]
    head = next(starts(env, agent, pairs))
    seeds, data = next(env.episodes(agent, pairs, 0.4, False))
    assert seeds == [pair[0] for pair in pairs]
    pool = experience(head, agent, 8, 4, 0.4)
    sampled = pool.take(torch.tensor([4, 0, 5]))
    history = sampled.state.brain_carry["experience"]
    assert len(history.visits) == 6
    assert history.visits.sum().item() == 16
    before = tree_map(torch.clone, sampled.state)
    out = sampled.compare(agent, population, 7, 0.4)
    tree_map(torch.testing.assert_close, before, sampled.state)
    for name, value in out.items():
        torch.testing.assert_close(value[:, 0], value[:, 2], rtol=0, atol=0, msg=name)
    for entry, (i, start) in enumerate(((1, 4), (0, 0), (2, 4))):
        f = data["frames"][i, start : start + 7]
        torch.testing.assert_close(out["reward"][entry, 0], f[..., FIELDS.index("reward")], rtol=0, atol=0)
        expected = f[..., FIELDS.index("after_energy")] * f[..., FIELDS.index("survived")]
        torch.testing.assert_close(out["reserve"][entry, 0], expected, rtol=0, atol=0)
        torch.testing.assert_close(out["call"][entry, 0], data["actions"][i, start : start + 7, :, 6])
    assert not torch.equal(out["call"][:, 0], out["call"][:, 1])
