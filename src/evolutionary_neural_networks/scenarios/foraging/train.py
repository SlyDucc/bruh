"""Train and evaluate a gradient-free joint motor policy on two-agent ecosystems."""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from evolutionary_neural_networks.scenarios.environments import SPAWN_LAYOUTS
from evolutionary_neural_networks.scenarios.evaluation.foraging import (
    EVAL_SEED_BASE,
    TRAIN_SEED_MOD,
    holdout_pairs,
)
from evolutionary_neural_networks.scenarios.foraging.actions import MOVES
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem, evaluate, validate_habitat
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize, save
from evolutionary_neural_networks.scenarios.foraging.fit import Fit, lives
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import eval_keys, train_worlds
from evolutionary_neural_networks.scenarios.stages import STAGES


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for checkpoints and scores")
    parser.add_argument("--start", type=Path, help="Joint checkpoint directory or a growing genome for a fresh readout")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=20267000)
    parser.add_argument("--batches", type=int, default=14)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--steps", type=int, default=stage1_defaults.STEPS)
    parser.add_argument("--interval", type=int, default=STAGES["stage2"].defaults["food_interval"])
    parser.add_argument("--standard-batches", type=int, default=6, help="Batches before adding extra food")
    parser.add_argument(
        "--habitat", type=validate_habitat, default="ecosystem", help="One habitat or a comma-separated mix by seed"
    )
    parser.add_argument("--spawn", choices=SPAWN_LAYOUTS, default="spread", help="Initial agent placement")
    parser.add_argument("--extra-food-density", type=float, default=0.05)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument(
        "--lifetime-rate", type=float, help="Update cue and action estimates during life (Stage 2 default: 0.8)"
    )
    parser.add_argument(
        "--transfer-ridge", type=float, default=0.05, help="Regularization toward transferred values (0 to disable)"
    )
    parser.add_argument("--explore", type=float, default=0.25)
    parser.add_argument("--eval-explore", type=float, default=0.08)
    parser.add_argument("--eval-worlds", type=int, default=64)
    parser.add_argument("--holdout-worlds", type=int, default=256)
    args = parser.parse_args(argv)
    if (
        min(args.steps, args.batches, args.worlds, args.eval_worlds) < 1
        or min(args.holdout_worlds, args.standard_batches) < 0
    ):
        parser.error("Invalid world, batch or step count")
    if args.stage == 2 and not 0 < args.interval < args.steps:
        parser.error("Stage 2 needs a food interval shorter than the episode")
    if any(x < 0 or not math.isfinite(x) for x in (args.extra_food_density, args.transfer_ridge)):
        parser.error("Food density and transfer regularization must be finite and nonnegative")
    if not 0 <= args.explore <= 1 or not 0 <= args.eval_explore <= 1 or not 0 <= args.discount < 1:
        parser.error("Invalid exploration rate or discount")
    if args.lifetime_rate is not None and not 0 < args.lifetime_rate <= 1:
        parser.error("Lifetime rate must be in (0, 1]")
    return args


def training_agent(args):
    """Use a transferred learning rate when available and retain Stage 1's original readout by default."""
    agent = initialize(args.seed, args.start)
    if agent.voice is not None or agent.feedback is not None:
        raise ValueError("Use foraging.evolve to continue a checkpoint with evolved action scores")
    rate = args.lifetime_rate if args.lifetime_rate is not None else agent.lifetime_rate
    if rate is None and args.stage == 2:
        rate = 0.8
    return replace(agent, lifetime_rate=rate)


def changes(layout, diff):
    _, motor, tool = layout.split(diff)
    return dict(
        steering=float(motor[: len(MOVES)].norm()),
        jump=float(motor[len(MOVES)].norm()),
        signal=float(motor[len(MOVES) + 1 :].norm()),
        interaction=float(tool.norm()),
    )


def advance(agent, fit, env, pairs, epsilon, prior, transfer_ridge):
    """Update every choice on the same trajectories and report the actual coefficient changes."""
    positive = negative = 0
    total = 0.0
    before = fit.count
    for _, data in env.episodes(agent, pairs, epsilon, True):
        rows = lives(data["samples"])
        reward = rows[:, -3]
        positive += int((reward > 0).sum())
        negative += int((reward < 0).sum())
        total += float(reward.double().sum())
        if agent.lifetime_rate is None:
            fit.add(rows)
        else:
            fit.add(rows[:, 1:], prediction=rows[:, 0])
    updated = fit.solve(transfer_ridge, prior) if prior is not None else fit.solve()
    stats = dict(
        live_steps=fit.count - before,
        positive=positive,
        negative=negative,
        net=total / (2 * len(pairs)),
        changes=changes(fit.layout, updated - agent.weights),
    )
    return replace(agent, weights=updated), stats


def train(args, agent, interval, output):
    fit = Fit.create(agent.policy.layout, agent.weights.device, args.discount)
    validation = list(
        zip(
            range(EVAL_SEED_BASE, EVAL_SEED_BASE + args.eval_worlds), eval_keys(20261228, args.eval_worlds), strict=True
        )
    )
    cold = not bool(agent.weights.any())
    # The system already accumulates earlier batches. Keep the prior fixed to avoid counting those batches twice.
    prior = None if cold or not args.transfer_ridge else agent.weights
    for n in range(1, args.batches + 1):
        start = time.perf_counter()
        density = 0.0 if n <= args.standard_batches else args.extra_food_density
        env = Ecosystem(args.steps, interval, density, habitat=args.habitat, spawn=args.spawn)
        pairs = train_worlds(args.seed, n - 1, args.worlds, 0, TRAIN_SEED_MOD)
        epsilon = 1.0 if cold and n == 1 else args.explore
        agent, stats = advance(agent, fit, env, pairs, epsilon, prior, args.transfer_ridge)
        folder = output / f"b{n:02}"
        save(folder, agent, n)
        stats.update(batch=n, first_seed=pairs[0][0], density=density, exploration=epsilon, total_steps=fit.count)
        if n in (1, 2, args.standard_batches, 10, args.batches):
            stats["validation"] = evaluate(agent, env, validation, args.eval_explore, folder / "validation")
        stats["seconds"] = time.perf_counter() - start
        line = json.dumps(stats, allow_nan=False)
        with (output / "history.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
    return agent


@torch.no_grad()
def main(argv=None):
    args = options(argv)
    with torch.device(args.device):
        env = capture_run_environment(argv)
        agent = training_agent(args)
        args.lifetime_rate = agent.lifetime_rate
        manifest = complete_run_manifest(env, args, agent.brain.config)
        interval = args.interval if args.stage == 2 else 0
        output = args.out
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("Starting joint training", agent.policy.layout, agent.weights.device, flush=True)
        agent = train(args, agent, interval, output)
        scores = {}
        if args.holdout_worlds:
            pairs = holdout_pairs(args.holdout_worlds)
            densities = {"standard": 0.0}
            if args.extra_food_density:
                densities["rich"] = args.extra_food_density
            for name, density in densities.items():
                game = Ecosystem(args.steps, interval, density, habitat=args.habitat, spawn=args.spawn)
                scores[name] = evaluate(agent, game, pairs, args.eval_explore, output / name, recording=True)
                print("Holdout", name, scores[name], flush=True)
        (output / "summary.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
