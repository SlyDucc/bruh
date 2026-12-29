"""Refine a shared foraging policy on matched continuations from ordinary ecosystem lives."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import refinement, voice
from evolutionary_neural_networks.scenarios.foraging.continuations import Lives


def parameters(agent):
    """Start new projections at zero and preserve the values in a transferred policy."""
    calls = agent.voice.weights if agent.voice else agent.weights.new_zeros(voice.WIDTH)
    body = agent.feedback if agent.feedback is not None else agent.weights.new_zeros(refinement.WIDTH)
    return torch.cat((calls, body)).cpu().double().numpy()


def policy(agent, vector):
    weights = torch.as_tensor(vector, dtype=agent.weights.dtype, device=agent.weights.device)
    calls, body = weights.split([voice.WIDTH, refinement.WIDTH], -1)
    return replace(agent, voice=voice.Voice(calls), feedback=body)


def scales():
    """Keep mutation scales separate for call logits, direction gains and the joint action values."""
    calls = [0.25, 0.35, 0.8, 0.6, 0.25, 0.6, 0.3, 0.3] * 2
    response = [0.4, 0.4, 0.9, 0.7] * (2 * voice.VECTORS)
    body = [0.14, 0.17, 0.17, 0.2, 0.2, 0.2, 0.65] * refinement.OUTPUTS
    return np.array(calls + response + body)


@dataclass(frozen=True)
class Population:
    """Track the center and diagonal variance of a distribution over shared policies."""

    center: np.ndarray
    variance: np.ndarray

    @classmethod
    def create(cls, agent):
        return cls(parameters(agent), scales() ** 2)

    def sample(self, rng, size):
        perturbations = rng.normal(size=(size // 2, len(self.center))) * np.sqrt(self.variance)
        offsets = np.concatenate((perturbations, -perturbations), 0)[: size - 1]
        return np.vstack([self.center, self.center + offsets])

    def update(self, finalists, scores):
        """Move toward the best half of the retested policies with a floor on future exploration."""
        n = max(1, len(finalists) // 2)
        selected = finalists[np.argsort(-scores, kind="stable")[:n]]
        center = self.center + 0.6 * (selected.mean(0) - self.center)
        spread = np.mean((selected - self.center) ** 2, 0)
        variance = 0.9 * self.variance + 0.1 * spread
        return Population(center, variance.clip(0.1 * scales() ** 2, 2.0 * scales() ** 2))


@dataclass(frozen=True)
class Pool:
    lives: Lives
    probabilities: np.ndarray

    @classmethod
    def create(cls, lives):
        """Mix uniform draws with draws balanced across current reserve levels, including solitary survivors."""
        bodies = lives.state.bodies
        level = torch.where(bodies.alive, bodies.energy, torch.inf).amin(-1) / lives.cfg.body.max_energy
        bins = (level * 3).long().clamp(0, 2).cpu().numpy()
        counts = np.bincount(bins)
        balanced = 1.0 / (np.count_nonzero(counts) * counts[bins])
        return cls(lives, 0.5 * (balanced + 1 / len(level)))

    def draw(self, rng, n):
        size = len(self.probabilities)
        indices = rng.choice(size, n, replace=n > size, p=self.probabilities)
        return self.lives.take(torch.tensor(indices, device=self.lives.state.step.device))


@dataclass(frozen=True)
class Race:
    horizon: int
    discount: float
    epsilon: float
    samples: int
    rounds: int

    def returns(self, starts, agent, candidates):
        """The joint objective sums the two actual energy changes on each step."""
        rows = torch.as_tensor(candidates, dtype=agent.weights.dtype, device=agent.weights.device)
        calls, feedback = rows.split([voice.WIDTH, refinement.WIDTH], -1)
        outcomes = starts.compare(agent, calls, self.horizon, self.epsilon, feedback=feedback)
        reward = outcomes["reward"].sum(-1).cpu().numpy()
        return reward @ (self.discount ** np.arange(self.horizon))

    def compete(self, rng, pools, agent, candidates):
        """Always retain row zero, so each new round has a common reference on fresh starting states."""
        ids = np.arange(len(candidates))
        stages = []
        for i in range(self.rounds):
            n = self.samples * 2**i
            data = [self.returns(pool.draw(rng, n), agent, candidates[ids]) for pool in pools]
            returns = np.concatenate(data, 0)
            advantage = returns - returns[:, :1]
            stages.append((ids, advantage))
            if i + 1 < self.rounds:
                ranks = np.argsort(-advantage[:, 1:].mean(0), kind="stable")
                ids = ids[np.r_[0, 1 + ranks[: len(ids) // 2 - 1]]]
        return stages
