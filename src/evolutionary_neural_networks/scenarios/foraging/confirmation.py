"""Compare a nominated challenger to the learning incumbent only on later, paired training maps."""

from dataclasses import dataclass, field

import numpy as np

from evolutionary_neural_networks.scenarios.foraging.rollout import Agent


@dataclass
class Nominee:
    agent: Agent
    generation: int
    index: int
    slot: int
    gains: list[np.ndarray] = field(default_factory=list)

    def evidence(self):
        # Keep environments equally weighted. Partners share a world and contribute one paired difference.
        differences = np.concatenate(self.gains, axis=1)
        tasks, maps = differences.shape
        mean = float(differences.mean())
        error = None
        if maps > 1:
            error = float(np.sqrt(differences.var(axis=1, ddof=1).sum() / maps) / tasks)
        return dict(
            generation=self.generation,
            index=self.index,
            slot=self.slot,
            batches=len(self.gains),
            wins=sum(int(batch.mean() > 0) for batch in self.gains),
            maps=tasks * maps,
            gain=mean,
            standard_error=error,
        )


@dataclass
class Contest:
    """Spend one existing mutation slot on a fixed-length comparison without replaying any life."""

    batches: int
    margin: float
    pending: Nominee | None = None

    def __post_init__(self):
        if self.batches < 2 or not np.isfinite(self.margin) or self.margin < 0:
            raise ValueError("Use at least two confirmation batches and a finite nonnegative margin")

    def prepare(self, family, *, donor, wiring_edits):
        if self.pending is None:
            return family
        # The donor, if present, is always in slot one. Prefer the first ordinary mutation after mobility.
        last = len(family.action) - 1 - 2 * bool(wiring_edits)
        if last <= int(donor):
            raise ValueError("No mutation slot available to confirm a challenger")
        self.pending.slot = min(last, 2 + int(donor))
        return family.with_reference(self.pending.agent, slot=self.pending.slot)

    def decide(self, family, generation, reserve, proposal):
        """Record the screening winner or a fresh confirmation batch, never both for the same contest."""
        values = np.asarray(reserve, dtype=np.float64)
        if values.ndim == 2:
            values = values[None]
        if values.ndim != 3 or values.shape[-1] != len(family.action) or not np.isfinite(values).all():
            raise ValueError("Expected finite per-map scores for every policy in each environment")
        nominee = self.pending
        if nominee is None:
            if proposal:
                self.pending = Nominee(family.member(proposal), generation, proposal, proposal)
            return 0, dict(event="nominated" if proposal else "none", proposal=proposal)
        if generation != nominee.generation + len(nominee.gains) + 1:
            raise ValueError("Confirm each challenger once per following generation")
        delta = values[:, :, nominee.slot] - values[:, :, 0]
        if nominee.gains and delta.shape != nominee.gains[0].shape:
            raise ValueError("Use the same environment and map counts throughout confirmation")
        nominee.gains.append(delta)
        evidence = nominee.evidence()
        if len(nominee.gains) < self.batches:
            return 0, dict(event="checking", **evidence)
        self.pending = None
        consistent = 2 * evidence["wins"] > self.batches
        promote = consistent and evidence["gain"] > self.margin * evidence["standard_error"]
        return nominee.slot if promote else 0, dict(event="promoted" if promote else "rejected", **evidence)

    def learn(self, change):
        # Validation also supplies updates between generations. Its scores never enter the comparison.
        if self.pending is not None:
            update = change.for_policy(self.pending.slot)
            self.pending.agent = update.agent(self.pending.agent)
