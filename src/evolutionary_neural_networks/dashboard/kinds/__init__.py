"""The kinds of run the dashboard knows. A run directory belongs to the first kind that detects it."""

from __future__ import annotations

from evolutionary_neural_networks.dashboard.kinds.base import RunContext, RunKind
from evolutionary_neural_networks.dashboard.kinds.es import EsKind
from evolutionary_neural_networks.dashboard.kinds.train import TrainKind

# EsKind first: a search run gets a run.json when it has notes, which TrainKind would also detect.
KINDS: tuple[type[RunKind], ...] = (EsKind, TrainKind)


def build_kinds(ctx: RunContext) -> list[RunKind]:
    return [cls(ctx) for cls in KINDS]
