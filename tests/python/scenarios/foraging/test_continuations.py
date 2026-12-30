"""Require branched and uninterrupted ecosystem lives to agree across value changes and memory updates."""

from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator, holdout_pairs
from evolutionary_neural_networks.scenarios.foraging.benchmark import CONFIG, Ecosystem
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize
from evolutionary_neural_networks.scenarios.foraging.continuations import Lives, experience, starts
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS, begin
from evolutionary_neural_networks.scenarios.foraging.search import Pool
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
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


def _nearby_callers():
    weights = torch.zeros(WIDTH)
    weights[0] = 1
    agent = replace(initialize(701), lifetime_rate=0.8, voice=Voice(weights))
    cfg = replace(CONFIG, body=replace(CONFIG.body, signal_channels=1))
    chem = compile_catalog()
    env = ForagingEvaluator(chem, cfg, 20, spawn="cluster")
    state, seeds, _ = next(env.world_batches(agent.brain, 1, holdout_pairs(4)))
    state, plan = begin(state, seeds, agent, chem, 20, 4)
    return agent, Lives(state, plan, 4, chem, cfg)


def test_receipts_replay_the_first_audible_decision_and_the_following_energy_changes():
    agent, head = _nearby_callers()
    original, stats = head.run(agent, 20, 0.4)
    receipts = []
    tracked, _ = head.run(agent, 16, 0.4, receipts=receipts)
    tracked, _ = tracked.run(agent, 4, 0.4)
    tree_map(torch.testing.assert_close, original.state, tracked.state)
    heard = stats["heard"][:, :16].ne(0).any(-1)
    ids = heard.any(-1).nonzero().flatten()
    assert len(ids) > 1
    times = heard[ids].int().argmax(-1)
    (saved,) = receipts
    torch.testing.assert_close(saved.state.step.long(), times)
    torch.testing.assert_close(saved.plan, head.plan[ids])
    _, replay = saved.run(agent, 5, 0.4)
    for name, value in replay.items():
        expected = stats[name][ids[:, None], times[:, None] + torch.arange(5)]
        torch.testing.assert_close(value, expected, rtol=0, atol=0, msg=name)


def test_optional_replay_preserves_regular_draws_and_ignores_silence_and_duplicate_starts():
    agent, head = _nearby_callers()
    extra = []
    regular = experience(head, agent, 9, 5, 0.4, receipts=extra)
    plain = experience(head, agent, 9, 5, 0.4)
    tree_map(torch.testing.assert_close, regular.state, plain.state)
    assert extra and all((item.state.step % 5).ne(0).all() for item in extra)
    assert all(item.state.step.max() < 9 for item in extra)
    pool = Pool.create(regular)
    mixed = pool.with_receipts(extra)
    size = len(pool.probabilities)
    np.testing.assert_allclose(mixed.probabilities[:size], pool.probabilities * 0.5)
    np.testing.assert_allclose(mixed.probabilities[size:].sum(), 0.5)
    silent = []
    muted = replace(agent, voice=replace(agent.voice, mode="mute"))
    experience(head, muted, 9, 5, 0.4, receipts=silent)
    assert not silent and pool.with_receipts(silent) is pool
