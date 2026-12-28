"""Compare one extra layer with the same mutated child on fresh training worlds."""

from copy import copy
from dataclasses import replace

import numpy as np

from evolutionary_neural_networks.scenarios.evolution.depth import DepthMutation
from evolutionary_neural_networks.scenarios.evolution.layer_cost import layer_cost
from evolutionary_neural_networks.scenarios.evolution.progress import DepthProgress
from evolutionary_neural_networks.scenarios.evolution.selection import top_genomes
from evolutionary_neural_networks.tensors import as_numpy


def trial_score(train_step, ctx, gen, offset, genomes, index) -> float:
    """Score the same slot without advancing selection memory, finalist races or training prefetch."""
    probe = copy(ctx)
    args = ctx.args
    probe.args = replace(
        args,
        seed=args.seed + gen * args.finalist_seeds + offset,
        gens=gen + 1,
        finalists=0,
        finalist_seeds=0,
        paired_gate=False,
    )
    probe.paired_race = None
    scores, _ = train_step(probe, gen, genomes)
    score = float(scores[index])
    if args.selection == "memory":
        # Both children have the same age, so the uncertainty penalty cancels.
        score -= float(layer_cost(args, genomes)[index])
    return float(np.float32(score))


class LayerTrials:
    """Offer depth mutations only at a training plateau and retain them only on two paid wins."""

    def __init__(self, args, saved):
        self.elites = args.elites
        self.mutation = DepthMutation(getattr(args, "mut_add_layers", 0.0), getattr(args, "mut_del_layers", 0.0))
        self.progress = DepthProgress(getattr(args, "layer_window", 64))
        if saved is not None and "depth_progress" in saved.state:
            state = saved.state["depth_progress"]
            self.progress.restore(state, generations=saved.state["gen"] + 1)
            eligible = state["eligible"]
            if self.progress.window != args.layer_window or self.progress.ready != (eligible is not None):
                raise ValueError("Invalid saved layer progress")
            if eligible is not None and (len(eligible) != args.pop or not all(type(x) is bool for x in eligible)):
                raise ValueError("Invalid saved layer eligibility")
            self.mutation.eligible = eligible

    def snapshot(self) -> dict:
        return {**self.progress.snapshot(), "eligible": self.mutation.eligible}

    def observe(self, row, fitness, capacity):
        """Take the fitness before any conversion to ranks, selection memory or race priorities."""
        if row.get("layer_trial") == "accepted":
            selected = top_genomes(as_numpy(fitness, np.float32), self.elites)
            row["layer_trial_selected"] = row["layer_trial_child"] in selected
            if row["layer_trial_selected"]:
                self.progress.reset()
        scores = row.pop("parent_fitness", fitness)
        self.mutation.eligible = None
        mean = row.get("layer_fitness_mean", row.get("fitness_mean"))
        if mean is None or capacity.will_widen:
            self.progress.reset()
        else:
            self.progress.observe(mean)
        threshold = self.progress.threshold
        if self.progress.ready and threshold is not None:
            self.mutation.eligible = (as_numpy(scores, np.float64) > threshold).tolist()
        row.update(layer_ready=self.progress.ready, layer_threshold=threshold)

    def prepare(self, gen, genomes, capacity, score):
        """Compare a single slot at one batch shape and release any storage used only by a failed trial."""
        genomes = capacity.prepare(genomes)
        trial = self.mutation.trial
        if trial is None:
            return genomes, {"layer_trial": None}
        control = trial.control(genomes)
        gains = []
        if score is not None:
            for offset in (12_333, 17_337):
                base = score(gen, offset, control, trial.child)
                gains.append(score(gen, offset, genomes, trial.child) - base)
        accepted = bool(gains) and all(gain > 0 for gain in gains)
        if not accepted:
            genomes = capacity.prepare(trial.discard(control))
        return genomes, {
            "layer_trial": "accepted" if accepted else "rejected",
            "layer_trial_gains": gains,
            "layer_trial_parent": trial.parent,
            "layer_trial_child": trial.child,
        }
