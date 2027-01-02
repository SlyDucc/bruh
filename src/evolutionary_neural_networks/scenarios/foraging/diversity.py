"""Preserve alternative seasonal policies by completed terrain changes on fixed or fresh worlds."""

from dataclasses import dataclass, field, replace

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import rollout, seasonal_evaluation


@dataclass(frozen=True)
class Elite:
    agent: rollout.Agent
    generation: int
    index: int
    reserve: float
    rank: float = 0.0
    checks: int = 0

    def describe(self, bins):
        row = dict(bins=bins, generation=self.generation, index=self.index, reserve=self.reserve)
        if self.checks:
            row.update(rank=self.rank, checks=self.checks)
        return row


def niches(data, start):
    """Separate no edits, one, two to three, four to seven and successively wider ranges."""
    panel = {name: data[name][start:] for name in ("edits", "target")}
    dug, built = seasonal_evaluation.terrain_edits(panel)
    digs, placements = (edits.sum(axis=(0, 2, 3)) for edits in (dug, built))
    return [(int(a).bit_length(), int(b).bit_length()) for a, b in zip(digs, placements, strict=True)]


def _nearby(changed, targets):
    """Find worlds where one individual made consecutive edits at two different sites in the same reach area."""
    # Group by body before ordering events by time. Two one-cell reaches can span two cells on any axis.
    world, sibling, actor, tick = np.nonzero(changed.swapaxes(2, 3))
    sites = targets[world, sibling, tick, actor, :3]
    distance = np.abs(np.diff(sites, axis=0)).max(axis=-1)
    same_body = (np.diff(world) == 0) & (np.diff(sibling) == 0) & (np.diff(actor) == 0)
    nearby = same_body & (distance > 0) & (distance <= 2)
    found = np.zeros(changed.shape[:2], dtype=bool)
    found[world[1:][nearby], sibling[1:][nearby]] = True
    return found


def fresh_niches(data):
    """Count independent worlds with excavation, construction and repeated work by one body."""
    dug, built = seasonal_evaluation.terrain_edits(data)
    live = data["track"][..., 5].astype(bool)
    dug &= live
    built &= live
    nearby = _nearby(dug | built, data["target"])
    flags = np.stack((dug.any(axis=(2, 3)), built.any(axis=(2, 3)), nearby), -1)
    return [tuple(int(n).bit_length() for n in row) for row in flags.sum(axis=0)]


@dataclass
class Archive:
    """Choose diverse parents on training worlds without changing the incumbent selection criterion."""

    entries: dict[tuple[int, ...], Elite] = field(default_factory=dict)

    def parent(self, rng):
        keys = sorted(self.entries)
        key = keys[int(rng.integers(len(keys)))]
        return self.entries[key], key

    def update(self, family, generation, keys, reserve):
        for index, key in enumerate(keys):
            score = float(reserve[index])
            if key not in self.entries or score > self.entries[key].reserve:
                self.entries[key] = Elite(family.member(index), generation, index, score)

    def refresh(self, family, generation, keys, reserve, donor=None, *, fitness=None):
        """Reassign the donor by its new behavior and retain its evidence across disjoint training batches."""
        # Slot zero already gets every generation. Comparing each sibling only to that slot keeps a weak
        # set of siblings from boosting their parent's rank. Each world contributes one win, half a tie or zero.
        prior = self.entries.pop(donor) if donor is not None else None
        values = reserve if fitness is None else fitness
        ranks = (0.5 + 0.5 * np.sign(values - values[:, :1])).mean(0)
        means = reserve.mean(0)
        for index, key in enumerate(keys[1:], start=1):
            old = prior if index == 1 else None
            score, rank = float(means[index]), float(ranks[index])
            if old is not None:
                score = old.reserve + (score - old.reserve) / (old.checks + 1)
                rank = old.rank + (rank - old.rank) / (old.checks + 1)
            current = self.entries.get(key)
            if current and (current.rank, current.reserve) >= (rank, score):
                continue
            if old is None:
                self.entries[key] = Elite(family.member(index), generation, index, score, rank, 1)
            else:
                self.entries[key] = replace(old, reserve=score, rank=rank, checks=old.checks + 1)

    def describe(self):
        return [entry.describe(key) for key, entry in sorted(self.entries.items())]


def paired_winner(reserve, margin):
    """Give every child the same unseen training maps and compare only against the current incumbent."""
    differences = reserve - reserve[:, :1]
    gain = differences.mean(axis=0)
    if margin:
        gain -= margin * differences.std(axis=0, ddof=1) / np.sqrt(len(differences))
    return int(gain.argmax()), gain
