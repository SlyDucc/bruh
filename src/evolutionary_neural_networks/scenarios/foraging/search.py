"""Refine a shared foraging policy on matched continuations from ordinary ecosystem lives."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    context,
    exploration,
    places,
    refinement,
    sight,
    valuation,
    voice,
)
from evolutionary_neural_networks.scenarios.foraging.continuations import Lives, combine

BASE = voice.WIDTH + refinement.WIDTH
BLOCKS = (
    "send",
    "listen",
    "speech",
    "tools",
    "motion",
    "senses",
    "sight",
    "valuation",
    "explore",
    "places",
    "health",
    "all",
)


def parameters(agent):
    """Start new projections at zero and preserve the values in a transferred policy."""
    calls = agent.voice.weights if agent.voice else agent.weights.new_zeros(voice.WIDTH)
    body = agent.feedback if agent.feedback is not None else agent.weights.new_zeros(refinement.WIDTH)
    extra = tuple(x for x in (agent.responses, agent.exploration, agent.place_weights) if x is not None)
    return torch.cat((calls, body, *extra)).cpu().double().numpy()


def _split(agent, weights):
    context_width = 0 if agent.responses is None else agent.responses.shape[-1]
    rate_width = 0 if agent.exploration is None else exploration.WIDTH
    place_width = 0 if agent.place_weights is None else places.WIDTH
    widths = (voice.WIDTH, refinement.WIDTH, context_width, rate_width, place_width)
    calls, body, extra, rates, locations = weights.split(widths, -1)
    return (
        calls,
        body,
        extra if context_width else None,
        rates if rate_width else None,
        locations if place_width else None,
    )


def policy(agent, vector):
    weights = torch.as_tensor(vector, dtype=agent.weights.dtype, device=agent.weights.device)
    calls, body, responses, rates, locations = _split(agent, weights)
    return replace(
        agent, voice=voice.Voice(calls), feedback=body, responses=responses, exploration=rates, place_weights=locations
    )


def scales(width=BASE, *, adaptive=False, with_places=False):
    """Keep mutation scales separate for call logits, direction gains and the joint action values."""
    if with_places:
        inherited = scales(width - places.WIDTH, adaptive=adaptive)
        return np.concatenate((inherited, places.SCALES))
    if adaptive:
        inherited = scales(width - exploration.WIDTH)
        rates = [0.85, 0.75, 0.75, 0.65, 0.65, 0.85, 0.85, 1.25, 1.0, 1.0, 0.8] * 2
        return np.concatenate((inherited, rates))
    calls = [0.25, 0.35, 0.8, 0.6, 0.25, 0.6, 0.3, 0.3] * 2
    response = [0.4, 0.4, 0.9, 0.7] * (2 * voice.VECTORS)
    body = [0.14, 0.17, 0.17, 0.2, 0.2, 0.2, 0.65] * refinement.OUTPUTS
    extra = []
    if width > BASE:
        tools = [1.1, 1.4, 1.7, 1.2, 0.8, 0.8, 1.1, 1.1, 0.3, 0.6, 0.7, 0.8] * context.VERBS
        private = [0.7, 0.7, 0.2, 0.5, 0.3, 0.3, 2.0, 4.0]
        extra = tools + private * 2 + (private + [1.0]) * (2 * voice.VECTORS)
    if width >= BASE + context.LOCAL_WIDTH:
        senses = [0.2, 0.2, 0.2, 0.3, 0.3, 1.2, 0.25, 0.4, 0.4, 0.45, 1.2, 0.6]
        extra += [scale for scale in senses for _ in range(context.STATE)]
    if width - BASE in context.CAMERA:
        visual = [0.4, 0.3, 0.45, 0.45, 0.5, 0.5, 0.5, 1.5]
        extra += visual * (sight.WIDTH // sight.FEATURES)
    if width - BASE in context.VALUED:
        personal = [0.08, 0.1, 0.15, 0.2, 0.08, 0.15, 0.3, 0.6]
        heard = [0.35, 0.35, 1.0, 1.0] * 2 + [1.0, 1.0, 3.0, 3.0] * (2 * valuation.VERBS)
        extra += personal * 2 + heard
    return np.array(calls + response + body + extra)


def _health_mask(width, adaptive):
    """Select the health deficit column of each available projection without adding new readouts."""
    active = np.zeros(width, dtype=bool)
    active[voice.WIDTH : BASE].reshape(-1, refinement.INPUTS)[:, 3] = True
    if adaptive:
        width -= exploration.WIDTH
        active[width:].reshape(-1, exploration.INPUTS)[:, 3] = True
    if width >= BASE + context.LOCAL_WIDTH:
        local = active[BASE + context.WIDTH : BASE + context.LOCAL_WIDTH]
        local.reshape(-1, context.STATE)[:, 2] = True
    if width - BASE in context.VALUED:
        start = width - valuation.WIDTH
        active[start : start + valuation.PERSONAL].reshape(-1, valuation.PRIVATE)[:, 4] = True
    return active


def mask(width, block, *, adaptive=False, with_places=False):
    """Group the old and new inputs to the same output so other readouts stay constant during a round."""
    if with_places:
        inherited = mask(width - places.WIDTH, block, adaptive=adaptive)
        return np.concatenate((inherited, np.full(places.WIDTH, block in ("places", "all"))))
    if block == "health":
        return _health_mask(width, adaptive)
    if adaptive:
        inherited = mask(width - exploration.WIDTH, block)
        return np.concatenate((inherited, np.full(exploration.WIDTH, block in ("explore", "all"))))
    labels = ["send"] * (2 * voice.INPUTS) + ["listen"] * (voice.WIDTH - 2 * voice.INPUTS)
    movement = refinement.INPUTS * refinement.MOTION
    labels += ["motion"] * movement + ["tools"] * (refinement.WIDTH - movement)
    if width > BASE:
        labels += ["tools"] * context.TOOLS + ["send"] * context.SEND + ["listen"] * context.LISTEN
    if width >= BASE + context.LOCAL_WIDTH:
        labels += ["senses"] * (context.LOCAL_WIDTH - context.WIDTH)
    if width - BASE in context.CAMERA:
        labels += ["sight"] * sight.MOTION + ["send"] * sight.SEND + ["listen"] * sight.LISTEN
    if width - BASE in context.VALUED:
        labels += ["valuation"] * valuation.PERSONAL + ["listen"] * valuation.SOCIAL
    if block == "all":
        return np.ones(width, dtype=bool)
    if block == "speech":
        return np.isin(labels, ("send", "listen"))
    return np.asarray(labels) == block


@dataclass(frozen=True)
class Population:
    """Track the center and diagonal variance of a distribution over shared policies."""

    center: np.ndarray
    variance: np.ndarray
    adaptive: bool = False
    with_places: bool = False

    @classmethod
    def create(cls, agent):
        center = parameters(agent)
        adaptive = agent.exploration is not None
        with_places = agent.place_weights is not None
        initial = scales(len(center), adaptive=adaptive, with_places=with_places)
        return cls(center, initial**2, adaptive, with_places)

    def active(self, block):
        return mask(len(self.center), block, adaptive=self.adaptive, with_places=self.with_places)

    def sample(self, rng, size, block="all"):
        perturbations = rng.normal(size=(size // 2, len(self.center))) * np.sqrt(self.variance)
        perturbations[:, ~self.active(block)] = 0
        offsets = np.concatenate((perturbations, -perturbations), 0)[: size - 1]
        return np.vstack([self.center, self.center + offsets])

    def update(self, finalists, scores, block="all"):
        """Replace any losing finalist in the update with the incumbent that beat it."""
        n = max(1, len(finalists) // 2)
        ranked = np.argsort(-scores, kind="stable")[:n]
        selected = np.where(scores[ranked, None] > 0.0, finalists[ranked], self.center)
        center = self.center + 0.6 * (selected.mean(0) - self.center)
        spread = np.mean((selected - self.center) ** 2, 0)
        variance = 0.9 * self.variance + 0.1 * spread
        initial = scales(len(center), adaptive=self.adaptive, with_places=self.with_places) ** 2
        variance = variance.clip(0.1 * initial, 2.0 * initial)
        active = self.active(block)
        return replace(
            self, center=np.where(active, center, self.center), variance=np.where(active, variance, self.variance)
        )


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

    def with_receipts(self, receipts):
        """Give equal probability mass to ordinary starts and extra starts with an audible observation."""
        if not receipts:
            return self
        count = sum(len(item.state.step) for item in receipts)
        probabilities = np.concatenate((self.probabilities, np.full(count, 1 / count)))
        return Pool(combine([self.lives, *receipts]), probabilities * 0.5)

    def injured(self):
        """Identify starts where a living body has less than its configured maximum health."""
        bodies = self.lives.state.bodies
        hurt = bodies.alive & (bodies.health < self.lives.cfg.body.max_health)
        return hurt.any(-1).cpu().numpy()

    def with_injuries(self):
        """Give recent damage a chance to influence selection while preserving ordinary starts."""
        injured = self.injured()
        if not injured.any():
            return self
        return replace(self, probabilities=0.5 * (self.probabilities + injured / injured.sum()))

    def draws(self, rng, sizes):
        """Draw round assignments together to avoid reusing starts whenever the pool has enough rows."""
        count = sum(sizes)
        size = len(self.probabilities)
        indices = rng.choice(size, count, replace=count > size, p=self.probabilities)
        rng.shuffle(indices)
        return torch.tensor(indices, device=self.lives.state.step.device).split(sizes)


@dataclass(frozen=True)
class Race:
    horizon: int
    discount: float
    epsilon: float
    samples: int
    rounds: int
    selection: str = "return"

    def score(self, outcomes, bodies):
        """Only the population ranking can exclude reserves left after death. Learning always sees signed changes."""
        discount = self.discount ** np.arange(self.horizon, dtype=np.float64)
        if self.selection == "return":
            return outcomes["reward"].sum(-1).cpu().numpy() @ discount
        if self.selection != "live-reserve":
            raise ValueError("Unknown selection metric")
        # Put the remaining weight on the final reserve. For survivors this is the discounted sum of changes.
        discount[:-1] *= 1 - self.discount
        before = torch.where(bodies.alive, bodies.energy, 0.0).sum(-1)
        retained = outcomes["reserve"].sum(-1).cpu().numpy()
        return retained @ discount - before.cpu().numpy()[:, None]

    def returns(self, starts, agent, candidates):
        """The two copies of each candidate share a group score and keep separate lifetime rewards."""
        rows = torch.as_tensor(candidates, dtype=agent.weights.dtype, device=agent.weights.device)
        calls, feedback, responses, rates, locations = _split(agent, rows)
        outcomes = starts.compare(
            agent,
            calls,
            self.horizon,
            self.epsilon,
            feedback=feedback,
            responses=responses,
            exploration=rates,
            place_weights=locations,
        )
        return self.score(outcomes, starts.state.bodies)

    def compete(self, rng, pools, agent, candidates):
        """Always retain row zero, so each new round has a common reference."""
        ids = np.arange(len(candidates))
        stages = []
        sizes = [self.samples * 2**i for i in range(self.rounds)]
        draws = [pool.draws(rng, sizes) for pool in pools]
        for i in range(self.rounds):
            data = [
                self.returns(pool.lives.take(rows[i]), agent, candidates[ids])
                for pool, rows in zip(pools, draws, strict=True)
            ]
            returns = np.concatenate(data, 0)
            advantage = returns - returns[:, :1]
            stages.append((ids, advantage))
            if i + 1 < self.rounds:
                ranks = np.argsort(-advantage[:, 1:].mean(0), kind="stable")
                ids = ids[np.r_[0, 1 + ranks[: len(ids) // 2 - 1]]]
        return stages
