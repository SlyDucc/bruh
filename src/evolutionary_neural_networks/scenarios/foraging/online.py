"""Measure the incoming policy once per fresh map before using that batch to choose its successor."""

import json
import math
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import checkpoint, confirmation, continual, seasonal_evaluation


def _cursor(path):
    if not path.is_file():
        return 0, 0
    state = json.loads(path.read_text())
    if not isinstance(state, dict):
        raise ValueError("Invalid map history in the continual checkpoint")
    first, maps = state.get("next_seed"), state.get("maps", 0)
    if type(first) is not int or not 0 <= first <= 2**32 or type(maps) is not int or maps < 0:
        raise ValueError("Invalid next seed or map count in the continual checkpoint")
    return first, maps


def seed_defaults(args, panels):
    """Continue above all maps seen by the saved policy unless a caller specifies its own seed ranges."""
    first = 0
    if args.continual:
        first, args.previous_maps = _cursor(args.start / "stream.json")
        args.next_seed = first
    if args.train_start is None:
        args.train_start = first or 810000
    if args.validation_start is None:
        args.validation_start = max(first, args.train_start + args.worlds * args.generations) if first else 850000
    if args.holdout_start is None:
        args.holdout_start = max(first, args.validation_start + panels * args.validation) if first else 860000


@dataclass
class Scores:
    path: Path
    maps: int = 0
    total: float = 0.0
    next_seed: int = 0

    def record(self, generation, phase, seeds, reserve, *, environment=None, lifespan=None, years=None):
        """Give each map one vote regardless of the number of competitors, partners or steps."""
        values = np.asarray(reserve, dtype=np.float64)
        if values.shape != (len(seeds),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite reserve score for each fresh map")
        batch = dict(generation=generation, phase=phase)
        if environment is not None:
            batch["environment"] = environment
        if lifespan is not None:
            lifespan = np.asarray(lifespan)
            if lifespan.shape != values.shape or not np.isfinite(lifespan).all():
                raise ValueError("Expected one finite lifespan for each fresh map")
            batch["years"] = years
        with self.path.open("a") as log:
            for index, (seed, score) in enumerate(zip(seeds, values, strict=True)):
                if lifespan is not None:
                    batch["lifespan_pct"] = float(lifespan[index])
                print(json.dumps(dict(batch, seed=int(seed), reserve=float(score))), file=log)
        self.maps += len(values)
        self.total += float(values.sum())
        if len(seeds):
            self.next_seed = max(self.next_seed, int(max(seeds)) + 1)

    def report(self):
        return dict(online_maps=self.maps, online_reserve=self.total / self.maps if self.maps else None)


def update_fraction(mode, new_maps, total):
    """Count maps once even if a larger family supplied more private updates on each one."""
    if not 0 < new_maps <= total:
        raise ValueError("Each update needs a batch of fresh maps")
    if mode == "constant":
        return 1.0
    if mode == "inverse-sqrt":
        return math.sqrt(new_maps / total)
    raise ValueError("Unknown consolidation schedule")


class Stream:
    """Share the same learning and measurement state across training and evaluation batches."""

    def __init__(self, args):
        self.scores = Scores(args.out / "online.jsonl", next_seed=args.next_seed)
        self.previous_maps = args.previous_maps
        self.applied = 0
        self.consolidation = args.consolidation
        self.score_from = args.score_from
        self.contest = None
        if args.confirmation_batches:
            self.contest = confirmation.Contest(args.confirmation_batches, args.confirmation_margin)

    def assess(self, family, generation, seeds, reserve, proposal, *, lifespan=None, years=None):
        # A winner selected on these maps would bias the reported gain. Score the incoming parent.
        incoming = None if lifespan is None else lifespan[:, 0]
        self.scores.record(generation, "training", seeds, reserve[:, 0], lifespan=incoming, years=years)
        stats = dict(incoming_reserve=float(reserve[:, 0].mean()), **self.scores.report())
        if self.contest is None:
            return proposal, stats
        fitness = reserve if lifespan is None else lifespan
        winner, stats["confirmation"] = self.contest.decide(family, generation, fitness, proposal)
        return winner, stats

    def retain(self, agent, archive, learning, row, steps):
        total = self.previous_maps + self.scores.maps
        fraction = update_fraction(self.consolidation, self.scores.maps - self.applied, total)
        change = learning.finish().scaled(fraction)
        if change.steps != steps:
            raise ValueError("Online update count differs from live transitions")
        if self.contest is not None:
            self.contest.learn(change)
        for key, entry in archive.entries.items():
            archive.entries[key] = replace(entry, agent=change.agent(entry.agent))
        self.applied = self.scores.maps
        row["learning"] = dict(fraction=fraction, total_maps=total, **change.report())
        return change.agent(agent)

    def evaluate(self, agent, archive, path, generation, trial, first, count, *, phase):
        learning = continual.Batch()
        stats = seasonal_evaluation.record(
            path,
            agent,
            generation,
            trial,
            first,
            count,
            score_from=self.score_from,
            learning=learning,
            report_maps=partial(self.scores.record, generation, phase),
        )
        stats.update(self.scores.report())
        steps = round(stats["steps"] * count * trial.ecosystem().config.max_agents)
        agent = self.retain(agent, archive, learning, stats, steps)
        checkpoint.save(path / "after", agent, generation)
        cursor = dict(next_seed=self.scores.next_seed, maps=self.previous_maps + self.scores.maps)
        (path / "after" / "stream.json").write_text(json.dumps(cursor) + "\n")
        return agent, stats
