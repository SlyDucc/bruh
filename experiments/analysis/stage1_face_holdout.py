"""Replay one Stage 1 checkpoint on 32 new layouts and print per-layout food as JSON.

The paired bootstrap measures variation across layouts for this single genome.
It cannot estimate variation across independent evolutionary runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.scenarios.evaluation.foraging import ForagingEvaluator, judge_pass
from evolutionary_neural_networks.scenarios.runner.stage_cli import parse_device
from evolutionary_neural_networks.scenarios.scripted import RandomAgent, ReactiveForager
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog

RUN = Path(__file__).resolve().parents[1] / "results" / "stage1-face-51acaae"
SEEDS = list(range(20_000, 20_032))
KEY = 20_000


def evaluate():
    summary = json.loads((RUN / "summary.json").read_text())
    args = summary["manifest"]["config"]["arguments"]
    genome, config, info = load_genome(RUN / "best_genome.npz")
    recorded = BrainConfig.from_dict(summary["manifest"]["config"]["brain"])
    if info["gen"] != summary["best_gen"] or config != recorded:
        raise ValueError("Checkpoint does not match the recorded training run")
    agents = args["agents_per_world"]
    world = WorldConfig(
        grid=Config(*args["grid"]),
        max_agents=agents,
        physics_ticks=args["physics_ticks"],
        fluid_flow=args["fluid_flow"],
    )
    evaluator = ForagingEvaluator(compile_catalog(), world, args["steps"])
    pairs = list(zip(SEEDS, rng.split(rng.key(KEY), len(SEEDS)), strict=True))
    brain = GrowingBrain(config)
    reactive = ReactiveForager()
    scores = {}
    for name, model, params in (
        ("plastic", brain, single_grouped(genome, agents, 1)),
        ("learning_off", brain, single_grouped(learning_off(genome), agents, 1)),
        ("random", RandomAgent(), torch.zeros((1, agents))),
        ("reactive", reactive, single_grouped(reactive.default_params(), agents, 1)),
    ):
        food, _ = evaluator.episode(model, params, pairs)
        scores[name] = food.mean(axis=(1, 2), dtype=np.float64)
    return summarize(scores, info["gen"], world.fluid_flow)


def summarize(scores, generation, fluid_flow):
    means = {name: float(values.mean()) for name, values in scores.items()}
    delta = scores["plastic"] - scores["learning_off"]
    samples = np.random.default_rng(42).choice(delta, (10_000, len(delta))).mean(axis=1)
    return {
        "seeds": SEEDS,
        "key": KEY,
        "best_gen": generation,
        "fluid_flow": fluid_flow,
        "means": means,
        # The replay checks the recorded verdict, which predates the blind control of ADR 0034.
        "stage1_pass": judge_pass(means["plastic"], means["learning_off"], means["random"], blind_food=0.0),
        "wins": int((delta > 0).sum()),
        "mean_gain": float(delta.mean()),
        "gain_bootstrap_95": np.percentile(samples, [2.5, 97.5]).tolist(),
        "by_seed": {name: values.tolist() for name, values in scores.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=parse_device, default=str(torch.get_default_device()))
    with torch.device(parser.parse_args().device):
        print(json.dumps(evaluate(), indent=2, allow_nan=False))
