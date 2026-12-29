"""Check signed delayed credit, lifetime boundaries and joint value updates."""

import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, MOVES
from evolutionary_neural_networks.scenarios.foraging.fit import Fit, design, lives
from evolutionary_neural_networks.scenarios.foraging.policy import LOCAL, Layout


def _pair():
    layout = Layout(1, 1)
    samples = torch.zeros((1, 4, 2, layout.shared + layout.projected + LOCAL + 6))
    samples[..., 1] = 1.0
    samples[0, :2, 0, -6:] = torch.tensor([[1, 0, 0, -1, 1, 1], [0, 1, 0, 20, 1, 0]])
    samples[0, :, 1, -6:] = torch.tensor(
        [[2, 0, 0, -2, 1, 1], [2, 0, 0, -3, 1, 1], [3, 0, 0, 3, 1, 1], [3, 0, 0, 2, 1, 1]]
    )
    return layout, samples


def test_terminal_and_time_limit_stop_bootstrap_within_each_life():
    layout, samples = _pair()
    samples[0, 2:, 0, -3] = 99
    rows = lives(samples)
    assert rows[:, -3].tolist() == [-1, 20, -2, -3, 3, 2]
    assert rows[:, -1].tolist() == [1, 0, 1, 1, 1, 0]
    fit = Fit.create(layout, "cpu", 0.99)
    fit.add(rows, block=3)
    x = design(rows[:, :-3], layout)
    y = x.roll(-1, 0) * rows[:, -1:]
    torch.testing.assert_close(fit.normal, (x.T @ (x - 0.99 * y)).double())
    torch.testing.assert_close(fit.target, (x.T @ rows[:, -3]).double())
    assert fit.count == 6
    samples[0, 1, 0, -1] = 1
    with pytest.raises(ValueError, match="survival"):
        lives(samples)


def test_delayed_bite_reward_changes_earlier_movement_even_across_a_block():
    layout, samples = _pair()
    rows = lives(samples)[:2]
    x = design(rows[:, :-3], layout)
    for gamma in (0.0, 0.99):
        fit = Fit.create(layout, "cpu", gamma)
        fit.add(rows, block=1)
        predicted = x @ fit.solve(ridge=0.0001)
        torch.testing.assert_close(predicted, torch.tensor([-1 + gamma * 20, 20]), atol=0.01, rtol=0.0)


def test_lifetime_estimate_counts_once_across_blocks_but_never_across_lives():
    layout, samples = _pair()
    rows = lives(samples)
    original = rows.clone()
    estimate = torch.tensor([2.0, 12.0, -8.0, 0.0, 4.0, -3.0])
    fit = Fit.create(layout, "cpu", discount=0.5)
    fit.add(rows, block=1, prediction=estimate)
    target = torch.tensor([3.0, 8.0, 6.0, -1.0, -2.5, 5.0])
    x = design(rows[:, :-3], layout)
    torch.testing.assert_close(fit.target, (x.T @ target).double())
    torch.testing.assert_close(rows, original)


def test_one_fit_updates_all_motor_choices_from_the_same_reward():
    layout = Layout(1, 1)
    rows = torch.zeros((5, layout.shared + layout.projected + LOCAL + 6))
    rows[:, 1] = 1
    rows[:, 2] = 1
    for i, row in enumerate(rows):
        row[-6:] = torch.tensor([len(MOVES) + i, i * len(AIMS) + 1, 1, 10, 1, 0])
    fit = Fit.create(layout, "cpu")
    fit.add(rows)
    _, motor, tool = layout.split(fit.solve())
    assert torch.all(motor[:5] > 0)
    assert torch.all(motor[len(MOVES) : len(MOVES) + 2] > 0)
    assert torch.all(tool[:, layout.shared] > 0)
    assert torch.all(tool[:, -LOCAL] > 0)
    assert torch.all(tool[:, 0] > 0)


def test_transfer_keeps_unobserved_moves_but_updates_observed_moves():
    layout, samples = _pair()
    rows = lives(samples)[:1]
    fit = Fit.create(layout, "cpu", discount=0)
    fit.add(rows)
    prior = torch.full((layout.size,), 3.0)
    retained = fit.solve(ridge=0.05, prior=prior)
    _, motor, tool = layout.split(retained)
    assert motor[1, 0].item() == pytest.approx((-1 + 0.05 * 3) / 1.05)
    assert motor[0, 0] == 3
    assert torch.all(tool == 3)
    assert torch.all(prior == 3)
    assert layout.split(fit.solve()).motor[0, 0] == 0
