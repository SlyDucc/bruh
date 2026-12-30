"""Fit the full action value by least-squares temporal difference learning on complete lives."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, MOVES, SIGNALS
from evolutionary_neural_networks.scenarios.foraging.policy import LOCAL, VERBS, Layout


def _indicator(ids, count):
    return (ids[:, None] == torch.arange(count, device=ids.device)).float()


def design(rows, layout: Layout):
    """Expand only the sampled joint action, using the basis of the policy's greedy search."""
    value, shared, local, choice = rows.split((layout.projected, layout.shared, LOCAL, 3), -1)
    move, interaction, signal = choice.long().unbind(-1)
    walking = _indicator(move % len(MOVES), len(MOVES))
    jump = (move >= len(MOVES)).float()[:, None]
    vocal = _indicator(signal - 1, len(SIGNALS) - 1)
    motor = torch.cat((walking, jump, vocal), -1)[..., None] * shared[:, None, :]
    verb = _indicator((interaction - 1) // len(AIMS), VERBS)
    direction = _indicator((interaction - 1) % len(AIMS), len(AIMS))
    target = torch.cat((shared, direction, local), -1)
    tool = verb[..., None] * target[:, None, :]
    return torch.cat((value, motor.flatten(1), tool.flatten(1)), -1)


def lives(steps):
    """Put each life in chronological order before dropping padding or splitting into blocks."""
    alive = steps[..., -2].bool()
    if not torch.equal(steps[:, :-1, :, -1].bool(), alive[:, 1:]):
        raise ValueError("Inconsistent survival between consecutive steps")
    rows = steps.transpose(1, 2)[alive.transpose(1, 2)]
    continuing = steps[..., -1].clone()
    continuing[:, -1] = 0
    rows[:, -1] = continuing.transpose(1, 2)[alive.transpose(1, 2)]
    return rows


@dataclass
class Fit:
    """Accumulate one Bellman system across batches, keeping no trajectory buffer between fits."""

    layout: Layout
    discount: float
    normal: Tensor
    target: Tensor
    second: Tensor
    count: int = 0

    @classmethod
    def create(cls, layout, device, discount=0.99):
        if not 0 <= discount < 1:
            raise ValueError("Discount must be in [0, 1)")
        system = torch.zeros((layout.size, layout.size), dtype=torch.float64, device=device)
        target = system.new_zeros(layout.size)
        return cls(layout, discount, system, target, target.clone())

    def add(self, rows, block=8192, *, prediction=None):
        """Use the next executed choice for bootstrapping and include the terminal reward exactly once."""
        reward = rows[:, -3]
        if prediction is not None:
            # Q = x @ weights + the prediction available at decision time. Fit only the residual.
            reward = reward - prediction + self.discount * rows[:, -1] * prediction.roll(-1)
        for start in range(0, len(rows), block):
            stop = min(start + block, len(rows))
            # Read one overlapping row so a block boundary never substitutes for death.
            features = design(rows[start : stop + 1, :-3], self.layout)
            x = features[: stop - start]
            future = features[1:]
            if stop == len(rows):
                future = torch.cat((future, torch.zeros_like(x[:1])))
            delta = torch.addcmul(x, future, rows[start:stop, -1:], value=-self.discount)
            self.normal.add_(x.T @ delta)
            self.target.add_(x.T @ reward[start:stop])
            self.second.add_(x.square().sum(0))
        self.count += len(rows)

    def solve(self, ridge=0.005, prior=None):
        """Shrink poorly supported coefficients toward the starting policy, or zero for a fresh fit."""
        if not self.count or ridge <= 0 or not isfinite(ridge):
            raise ValueError("Fitting requires samples and a positive ridge")
        system = self.normal.clone()
        penalty = self.second.clamp_min(0.0005 * self.count) * ridge
        system.diagonal().add_(penalty)
        target = self.target if prior is None else self.target + penalty * prior
        weights = torch.linalg.solve(system, target).float()
        if not torch.isfinite(weights).all():
            raise ValueError("Non-finite action-value fit")
        return weights
