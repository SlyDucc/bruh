"""Verify that signed outcomes change future choices only for the agent, action and cue that produced them."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import memory, reach
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, NEAR, Actions
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize, save
from evolutionary_neural_networks.scenarios.foraging.policy import TILE, selected_cells
from evolutionary_neural_networks.scenarios.foraging.train import options, training_agent


def _scene():
    cells = torch.zeros(2, NEAR + 1, TILE)
    cells[:, 13, :5] = torch.tensor([0.5, 0.25, 0.1, 0.3, 0.4])
    cells[:, 14, :5] = torch.tensor([0.2, 0.1, 0.6, 0.3, 0.4])
    return memory.start(torch.zeros(1, 2)), cells


@pytest.mark.parametrize("size", [1, NEAR + 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cue_distance_and_first_tie_match_cdist(device, size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    saved = memory.start(torch.zeros(3, 2, device=device))
    saved.cues.uniform_()
    saved.cues[:, 1] = saved.cues[:, 0]
    saved.last[:, 0] = 1
    cues = torch.rand(6, size, memory.CUE, device=device)
    cues[:, 0] = saved.cues[:, 1]
    expected, first = torch.cdist(cues, saved.cues, p=float("inf")).min(-1)
    distance, indices = memory._nearest(cues, saved.cues)
    assert torch.equal(distance, expected) and torch.equal(indices, first)
    slots, known = memory._lookup(saved, cues)
    assert torch.equal(slots, first)
    assert torch.equal(known, (expected < 0.04) & (first == 0))
    assert known[:, 0].all()


def _predict(state, cells, energy=50):
    actions = Actions.create("cpu")
    targets = actions.targets[1:].expand(2, -1, -1, -1)
    routes = actions.routes[1:].expand(2, -1, -1)
    return memory.predict(state, cells, targets, routes, torch.full((1, 2), float(energy)), 150), targets


def _step(state, cells, reward, *, verb=1, contact=13, energy=50, rate=1.0, alive=(True, True)):
    forecast, targets = _predict(state, cells)
    tool = (verb - 1) * len(AIMS) + 1 if verb else 0
    choice = torch.tensor([[0, tool, 0], [0, tool, 0]])
    cmd = Actions.create("cpu").commands(choice).view(1, 2, -1)
    trace = memory.selected(forecast, selected_cells(cells, targets, choice), choice)
    bite = cells[:, contact, :10].clone() if contact is not None else torch.full((2, 10), -1.0)
    return memory.learn(
        state,
        trace,
        cmd,
        torch.zeros(1, 2, 3),
        bite.view(1, 2, -1),
        torch.tensor([reward], dtype=torch.float32),
        torch.full((1, 2), float(energy)),
        150,
        torch.tensor([alive]),
        rate,
    )


def test_opposite_feedback_is_private_and_motion_costs_do_not_pollute_a_cue():
    state, cells = _scene()
    moved = _step(state, cells, [-0.5, -0.5], verb=0, contact=None)
    assert not moved.last.any()
    learned = _step(moved, cells, [-1.5, 2.5])
    for _ in range(5):
        learned = _step(learned, cells, [-0.5, -0.5], verb=0, contact=None)
    cells[:, 13, :3] *= 0.7
    values = _predict(learned, cells)[0].effect
    torch.testing.assert_close(values[:, 0, 1], torch.tensor([-1.0, 3.0]))
    assert not values[:, :, 0].any()
    assert not values[:, :, 1 + len(AIMS) :].any()
    assert not _predict(state, cells)[0].effect.any()


def test_actual_contact_replaces_intended_cue_and_changes_preferred_movement():
    state, cells = _scene()
    learned = _step(state, cells, [8, 8], contact=14, alive=(True, False))
    values = _predict(learned, cells)[0].effect
    assert values[0, 0, 1] == 0
    assert values[0, 1, 2] > 0
    assert not values[1].any()
    for new, old in zip(learned, state, strict=True):
        torch.testing.assert_close(new[1], old[1])


def test_miss_does_not_write_a_contact_value_and_payoff_reversal_updates_the_same_cue():
    state, cells = _scene()
    learned = _step(state, cells, [6, 6])
    missed = _step(learned, cells, [-1, -1], contact=None, rate=0.5)
    torch.testing.assert_close(missed.outcomes[:, 0, 0], torch.tensor([[0.5, 6.0, -0.5]]).expand(2, -1))
    torch.testing.assert_close(_predict(missed, cells)[0].effect[:, 0, 1], torch.full((2,), 2.75))
    reverse = _step(missed, cells, [-3, -3])
    assert (_predict(reverse, cells)[0].effect[:, 0, 1] == -3).all()
    assert (reverse.last > 0).sum().item() == 2


def test_capped_outcome_does_not_erase_a_larger_known_gain():
    state, cells = _scene()
    learned = _step(state, cells, [40, 60])
    capped = _step(learned, cells, [10, 10], energy=150)
    torch.testing.assert_close(_predict(capped, cells, 140)[0].effect[:, 0, 1], torch.tensor([10.0, 10.0]))
    torch.testing.assert_close(_predict(capped, cells, 50)[0].effect[:, 0, 1], torch.tensor([40.0, 60.0]))


def test_pose_estimates_use_actual_displacement_and_remain_local_to_each_body():
    state, cells = _scene()
    routes = Actions.create("cpu").routes[1:].expand(2, -1, -1)
    key, prior = reach.predict(state.visits, cells, routes)
    result = reach.pose(torch.tensor([[0, 0, 0], [1, 0, 0]]))
    counts = reach.record(state.visits, key[:, 1], result, torch.tensor([True, True]))
    _, posterior = reach.predict(counts, cells, routes)
    torch.testing.assert_close(prior[:, 1], torch.tensor([0.5, 0.5, 0.0]).expand(2, -1))
    torch.testing.assert_close(posterior[:, 1], torch.tensor([[2, 1, 0], [1, 2, 0]]) / 3)
    assert reach.pose(torch.tensor([[0, -1, 0], [0, 1, 0], [1, 1, 0]])).tolist() == [1, 1, 2]


def test_checkpoint_keeps_learning_rule_and_new_lives_start_empty(tmp_path):
    agent = replace(initialize(251), lifetime_rate=0.8)
    save(tmp_path / "agent", agent, 1)
    loaded = initialize(0, tmp_path / "agent")
    assert loaded.lifetime_rate == 0.8
    env = Ecosystem(14, 5, 0.05)
    pairs = holdout_pairs(2)
    _, train = next(env.episodes(loaded, pairs, 1.0, True))
    _, recorded = next(env.episodes(loaded, pairs, 1.0, False))
    rows = train["samples"]
    assert rows[:, 0, :, 0].count_nonzero() == 0
    assert rows[:, 1:, :, 0].count_nonzero() > 0
    torch.testing.assert_close(rows[..., -3], recorded["frames"][..., -1])
    torch.testing.assert_close(loaded.policy.actions.commands(rows[..., -6:-3].long()), recorded["actions"])
    path = tmp_path / "agent/values.npz"
    with np.load(path) as z:
        data = dict(z)
    np.savez(path, **{**data, "lifetime_rate": np.nan})
    with pytest.raises(ValueError, match="lifetime learning rate"):
        initialize(0, tmp_path / "agent")


def test_joint_stage2_starts_learning_and_respects_a_transferred_rate(tmp_path):
    stage1 = training_agent(options(["--out", "stage1"]))
    assert stage1.lifetime_rate is None
    save(tmp_path / "one", stage1, 1)
    flags = ["--stage", "2", "--out", "stage2", "--start"]
    stage2 = training_agent(options([*flags, str(tmp_path / "one")]))
    assert stage2.lifetime_rate == 0.8
    save(tmp_path / "two", replace(stage2, lifetime_rate=0.3), 2)
    assert training_agent(options([*flags, str(tmp_path / "two")])).lifetime_rate == 0.3
    assert training_agent(options([*flags, str(tmp_path / "two"), "--lifetime-rate", "0.9"])).lifetime_rate == 0.9


@pytest.mark.parametrize("value", ["0", "nan", "1.1", "-0.1"])
def test_invalid_rate_fails_before_simulation(value):
    with pytest.raises(SystemExit):
        options(["--out", "unused", "--lifetime-rate", value])
