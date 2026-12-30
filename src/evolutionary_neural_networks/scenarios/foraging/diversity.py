"""Preserve alternative seasonal policies by completed terrain edits on a common training panel."""

from dataclasses import dataclass, field

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import rollout, seasonal_evaluation


@dataclass(frozen=True)
class Elite:
    agent: rollout.Agent
    generation: int
    index: int
    reserve: float


def niches(data, start):
    """Separate no edits, one, two to three, four to seven and successively wider ranges."""
    panel = {name: data[name][start:] for name in ("edits", "target")}
    dug, built = seasonal_evaluation.terrain_edits(panel)
    digs, placements = (edits.sum(axis=(0, 2, 3)) for edits in (dug, built))
    return [(int(a).bit_length(), int(b).bit_length()) for a, b in zip(digs, placements, strict=True)]


@dataclass
class Archive:
    """Retain the highest survival-weighted reserve within each occupied MAP-Elites cell."""

    entries: dict[tuple[int, int], Elite] = field(default_factory=dict)

    def parent(self, rng):
        keys = sorted(self.entries)
        key = keys[int(rng.integers(len(keys)))]
        return self.entries[key], key

    def update(self, family, generation, keys, reserve):
        for index, key in enumerate(keys):
            score = float(reserve[index])
            if key not in self.entries or score > self.entries[key].reserve:
                self.entries[key] = Elite(family.member(index), generation, index, score)

    def describe(self):
        return [
            dict(bins=key, generation=entry.generation, index=entry.index, reserve=entry.reserve)
            for key, entry in sorted(self.entries.items())
        ]


def paired_winner(reserve, margin):
    """Give every child the same unseen training maps and compare only against the current incumbent."""
    differences = reserve - reserve[:, :1]
    gain = differences.mean(axis=0)
    if margin:
        gain -= margin * differences.std(axis=0, ddof=1) / np.sqrt(len(differences))
    return int(gain.argmax()), gain
