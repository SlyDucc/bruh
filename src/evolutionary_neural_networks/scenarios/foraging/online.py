"""Measure the incoming policy once per fresh map before using that batch to choose its successor."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from evolutionary_neural_networks.scenarios.foraging import checkpoint, confirmation, continual, seasonal_evaluation


@dataclass
class Scores:
    path: Path
    maps: int = 0
    total: float = 0.0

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

    def report(self):
        return dict(online_maps=self.maps, online_reserve=self.total / self.maps if self.maps else None)


def retain(agent, archive, learning, row, steps, *, contest=None):
    change = learning.finish()
    if change.steps != steps:
        raise ValueError("Online update count differs from live transitions")
    if contest is not None:
        contest.learn(change)
    change.archive(archive, row.get("generation"), row.get("source"))
    selected = change.for_policy(row.get("winner", 0))
    row["learning"] = selected.report()
    return selected.agent(agent)


class Stream:
    """Share the same learning and measurement state across training and evaluation batches."""

    def __init__(self, args):
        self.scores = Scores(args.out / "online.jsonl")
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
        return agent, stats
