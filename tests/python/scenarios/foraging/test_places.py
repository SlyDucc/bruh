"""Check path integration, independent local choices, and replay of private spatial memories."""

from dataclasses import replace

import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import places, voice
from evolutionary_neural_networks.scenarios.foraging.actions import Actions
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize
from evolutionary_neural_networks.scenarios.foraging.continuations import starts


def test_actual_moves_relocate_a_signed_outcome_without_sharing_or_reviving_it():
    live = torch.tensor([[True, True], [True, False]])
    memory = places.start(torch.zeros_like(live, dtype=torch.float32))
    travel = torch.tensor([[[1, 4, -1], [0, 1, -1]], [[0, 0, 1], [1, 0, 0]]])
    change = torch.tensor([[25.0, -7.0], [3.0, 6.0]])
    first = places.learn(memory, travel, change, live)
    assert not memory.any()
    assert not first[..., :2].any()
    assert not first[3].any()
    torch.testing.assert_close(first[:3, 0, 2], (change.flatten()[:3] / 10).tanh())
    moved = places.learn(first, travel, torch.zeros_like(change), live)
    torch.testing.assert_close(moved[:3, 0, :2], -travel.reshape(-1, 3)[:3, ::2].float())
    assert (moved[:3, 0, 3] == 1).all()
    assert not moved[3].any()
    returned = places.learn(moved, -travel, change * 0.01, live)
    assert not returned[:3, 0, :2].any()
    torch.testing.assert_close(returned[..., 2], first[..., 2])
    assert (returned[:3, 0, 3] == 2).all()


def test_stronger_new_outcome_can_reverse_a_place_even_without_moving():
    old = places.start(torch.zeros(1))
    move, live = torch.zeros(1, 3), torch.ones(1, dtype=torch.bool)
    first = places.learn(old, move, torch.tensor([2.0]), live)
    new = places.learn(first, move, torch.tensor([-9.0]), live)
    assert new[..., 2].count_nonzero() == 1
    assert new[0, 0, 2] < 0 and new[0, 0, 3] == 0
    assert not places.start(torch.zeros(1)).any()


def test_compass_rotates_past_sites_and_the_readout_can_reverse_course():
    scalar = torch.zeros(4, 16)
    scalar[:, 4:8] = torch.eye(4)
    motion = Actions.create("cpu").motion
    memory = places.start(torch.zeros(4))
    memory[:, 0] = torch.tensor([3.0, 0.0, 0.8, 300.0])
    _, vectors = places.describe(memory, scalar)
    expected = torch.tensor([[1.0, 0.0], [0.0, -1.0], [-1.0, 0.0], [0.0, 1.0]])
    torch.testing.assert_close(vectors[:, 0], expected)
    weights = torch.zeros(places.WIDTH)
    assert not places.project(weights, memory, scalar, motion).any()
    weights[0] = 1
    toward = places.project(weights, memory, scalar, motion)
    torch.testing.assert_close(toward[:, 1], expected[:, 0] * 0.8)
    torch.testing.assert_close(toward[:, 3], expected[:, 1] * 0.8)
    torch.testing.assert_close(places.project(-weights, memory, scalar, motion), -toward)
    row = torch.stack([weights, -weights, weights, -weights])
    individual = places.project(row, memory, scalar, motion)
    torch.testing.assert_close(individual[1::2], -toward[1::2])
    torch.testing.assert_close(individual[::2], toward[::2])


def test_zero_readout_preserves_ordinary_actions_and_restarts_with_empty_places():
    base = replace(initialize(97), lifetime_rate=0.8, voice=voice.Voice(torch.zeros(voice.WIDTH)))
    agent = replace(base, place_weights=torch.zeros(places.WIDTH))
    env = Ecosystem(12, 5, 0.0, grid=(32, 16, 32), season_steps=8)
    pairs = holdout_pairs(2)
    _, reference = next(env.episodes(base, pairs, 0.25, False))
    _, result = next(env.episodes(agent, pairs, 0.25, False))
    for key in result:
        torch.testing.assert_close(result[key], reference[key], atol=0, rtol=0)
    head = next(starts(env, agent, pairs))
    state, _ = head.run(agent, 6, 0.25)
    history = state.state.brain_carry["places"].unflatten(0, (2, 2))
    assert history[..., 2].count_nonzero() > 0
    clone = state.take(torch.tensor([1, 0, 1])).state.brain_carry["places"]
    torch.testing.assert_close(clone, history[[1, 0, 1]].flatten(0, 1))
    assert not next(starts(env, agent, pairs)).state.brain_carry["places"].any()
