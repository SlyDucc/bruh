"""Measure the incoming policy once per fresh map before using that batch to choose its successor."""

import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import checkpoint, confirmation, continual, seasonal_evaluation


def seed_defaults(args, panels):
    """Continue above all maps seen by the saved policy unless a caller specifies its own seed ranges."""
    cursor = args.start / "stream.json"
    first = 0
    if args.continual and cursor.is_file():
        state = json.loads(cursor.read_text())
        first = state.get("next_seed") if isinstance(state, dict) else None
        if type(first) is not int or not 0 <= first <= 2**32:
            raise ValueError("Invalid next map seed in the continual checkpoint")
    if args.continual:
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

    def record(self, generation, phase, seeds, reserve, *, environment=None):
        """Give each map one vote regardless of the number of competitors, partners or steps."""
        values = np.asarray(reserve, dtype=np.float64)
        if values.shape != (len(seeds),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite reserve score for each fresh map")
        batch = dict(generation=generation, phase=phase)
        if environment is not None:
            batch["environment"] = environment
        with self.path.open("a") as log:
            for seed, score in zip(seeds, values, strict=True):
                print(json.dumps(dict(batch, seed=int(seed), reserve=float(score))), file=log)
        self.maps += len(values)
        self.total += float(values.sum())
        if len(seeds):
            self.next_seed = max(self.next_seed, int(max(seeds)) + 1)

    def report(self):
        return dict(online_maps=self.maps, online_reserve=self.total / self.maps if self.maps else None)


def retain(agent, archive, learning, row, steps, *, contest=None):
    change = learning.finish()
    if change.steps != steps:
        raise ValueError("Online update count differs from live transitions")
    if contest is not None:
        contest.learn(change)
    for key, entry in archive.entries.items():
        archive.entries[key] = replace(entry, agent=change.agent(entry.agent))
    row["learning"] = change.report()
    return change.agent(agent)


class Stream:
    """Share the same learning and measurement state across training and evaluation batches."""

    def __init__(self, args):
        self.scores = Scores(args.out / "online.jsonl", next_seed=getattr(args, "next_seed", 0))
        self.score_from = args.score_from
        self.contest = None
        if args.confirmation_batches:
            self.contest = confirmation.Contest(args.confirmation_batches, args.confirmation_margin)

    def assess(self, family, generation, seeds, reserve, proposal):
        # A winner selected on these maps would bias the reported gain. Score the incoming parent.
        self.scores.record(generation, "training", seeds, reserve[:, 0])
        stats = dict(incoming_reserve=float(reserve[:, 0].mean()), **self.scores.report())
        if self.contest is None:
            return proposal, stats
        winner, stats["confirmation"] = self.contest.decide(family, generation, reserve, proposal)
        return winner, stats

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
        agent = retain(agent, archive, learning, stats, steps, contest=self.contest)
        checkpoint.save(path / "after", agent, generation)
        cursor = dict(next_seed=self.scores.next_seed)
        (path / "after" / "stream.json").write_text(json.dumps(cursor) + "\n")
        return agent, stats
