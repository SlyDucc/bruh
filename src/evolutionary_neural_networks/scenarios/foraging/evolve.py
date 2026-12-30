"""Evolve movement, interaction and communication together on paired Stage 2 ecosystem lives."""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.evaluation.foraging import EVAL_SEED_BASE, TRAIN_SEED_MOD, holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    context,
    continuations,
    exploration,
    places,
    search,
    templates,
    valuation,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem, add_world_options, evaluate, world_args
from evolutionary_neural_networks.scenarios.runner import stage1_defaults
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import eval_keys, train_worlds
from evolutionary_neural_networks.scenarios.stages import STAGES


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True, help="Directory with a fitted foraging checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=20264150)
    parser.add_argument("--generations", type=int, default=96)
    parser.add_argument("--context", action="store_true", help="Share private cue estimates with actions and speech")
    parser.add_argument("--blocks", nargs="+", choices=search.BLOCKS, default=["all"], help="Cycle mutation groups")
    parser.add_argument(
        "--camera-prior", action="store_true", help="Learn one initial camera color from the first training lives"
    )
    parser.add_argument(
        "--selection",
        choices=("return", "live-reserve"),
        default="return",
        help="Rank on discounted signed changes or count only reserves retained by living agents",
    )
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--worlds", type=int, default=64, help="Fresh episodes per density at each refresh")
    parser.add_argument("--duration", type=int, default=800)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument(
        "--listen-at-receipt", action="store_true", help="Also compare listener variants when agents hear one another"
    )
    parser.add_argument("--refresh", type=int, default=8)
    parser.add_argument("--samples", type=int, default=12, help="Starts per density for the first round")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=80)
    parser.add_argument("--explore", type=float, default=0.08)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--interval", type=int, default=STAGES["stage2"].defaults["food_interval"])
    add_world_options(parser)
    parser.add_argument("--extra-food-density", type=float, default=0.05)
    parser.add_argument("--validate-every", type=int, default=16)
    parser.add_argument("--eval-worlds", type=int, default=64)
    parser.add_argument("--eval-steps", type=int, default=1600)
    parser.add_argument("--holdout-worlds", type=int, default=256)
    parser.add_argument("--steps", type=int, default=stage1_defaults.STEPS, help="Holdout episode length")
    args = world_args(parser, argv)
    _check(args, parser)
    return args


options = parse_args


def _check(args, parser):
    counts = (
        args.generations,
        args.population,
        args.worlds,
        args.duration,
        args.stride,
        args.refresh,
        args.samples,
        args.rounds,
        args.horizon,
        args.validate_every,
        args.eval_worlds,
    )
    if min(counts) <= 0 or args.holdout_worlds < 0:
        parser.error("Counts must be positive except --holdout-worlds, which may be zero")
    if args.population >> (args.rounds - 1) < 2:
        parser.error("At least two candidates must reach the last round")
    if not 0 < args.interval < min(args.eval_steps, args.steps):
        parser.error("The food interval must be shorter than evaluation and holdout episodes")
    if not 0 <= args.explore <= 1 or not 0 <= args.discount < 1:
        parser.error("Invalid exploration rate or discount")
    if not 0 <= args.extra_food_density or not math.isfinite(args.extra_food_density):
        parser.error("Extra food density must be finite and nonnegative")
    if not args.start.is_dir():
        parser.error("--start must name a fitted checkpoint directory")


def settings(args):
    yield "standard", 0.0
    if args.extra_food_density:
        yield "rich", args.extra_food_density


def calibrate(args, base):
    """Fit a camera query before selection without copying a body's memories into any later life."""
    if not args.camera_prior or base.camera_prior is not None:
        return base
    if base.responses is None or len(base.responses) not in context.CAMERA:
        raise ValueError("--camera-prior needs a camera checkpoint or the sight group")
    agent = search.policy(base, search.parameters(base))
    samples = []
    for i, (_, density) in enumerate(settings(args)):
        env = Ecosystem.from_options(args, args.duration, args.interval, density)
        worlds = train_worlds(args.seed, i, args.worlds, 0, TRAIN_SEED_MOD)
        for lives in continuations.starts(env, agent, worlds):
            end, _ = lives.run(agent, args.duration, args.explore)
            samples.append(templates.retrieve(end.state.brain_carry["experience"]))
    prior = templates.pool(samples)
    return replace(base, camera_prior=prior.to(base.weights)) if prior[3] != 0 else base


def pools(args, agent, refresh):
    conditions = list(settings(args))
    for i, (_, density) in enumerate(conditions):
        game = Ecosystem.from_options(args, args.duration + args.horizon, args.interval, density)
        number = refresh * len(conditions) + i
        worlds = train_worlds(args.seed, number, args.worlds, 0, TRAIN_SEED_MOD)
        receipts = [] if args.listen_at_receipt and "listen" in args.blocks else None
        states = continuations.combine(
            continuations.experience(lives, agent, args.duration, args.stride, args.explore, receipts=receipts)
            for lives in continuations.starts(game, agent, worlds)
        )
        regular = search.Pool.create(states)
        yield regular, regular.with_receipts(receipts)


def validate(args, agent, generation):
    directory = args.out / f"g{generation:04}"
    checkpoint.save(directory, agent, generation)
    seeds = range(EVAL_SEED_BASE, EVAL_SEED_BASE + args.eval_worlds)
    pairs = list(zip(seeds, eval_keys(args.seed, args.eval_worlds), strict=True))
    summary = {}
    for name, density in settings(args):
        env = Ecosystem.from_options(args, args.eval_steps, args.interval, density)
        summary[name] = evaluate(agent, env, pairs, args.explore, directory / name)
    score = sum(row["reserve"] for row in summary.values()) / len(summary)
    return dict(generation=generation, score=score, worlds=summary)


def round_pools(training, block):
    """Match the sampled starting states to the group that can affect the next decision."""
    if block == "health":
        return [regular.with_injuries() for regular, _ in training]
    return [listener if block == "listen" else regular for regular, listener in training]


def evolve(args, base):
    rng = np.random.default_rng(args.seed)
    search_space = search.Population.create(base)
    race = search.Race(args.horizon, args.discount, args.explore, args.samples, args.rounds, args.selection)
    current = search.policy(base, search_space.center)
    best = validate(args, current, 0)
    print("Initial validation", json.dumps(best), flush=True)
    training = []
    for g in range(1, args.generations + 1):
        start = time.perf_counter()
        if (g - 1) % args.refresh == 0:
            training = list(pools(args, current, (g - 1) // args.refresh))
        block = args.blocks[(g - 1) % len(args.blocks)]
        candidates = search_space.sample(rng, args.population, block)
        selected = round_pools(training, block)
        stages = race.compete(rng, selected, current, candidates)
        ids, advantage = stages[-1]
        scores = advantage.mean(0)
        search_space = search_space.update(candidates[ids], scores, block)
        current = search.policy(base, search_space.center)
        stats = dict(generation=g, block=block, finalists=ids.tolist(), differences=scores.tolist())
        if block == "health":
            stats["injured_starts"] = [int(pool.injured().sum()) for pool in selected]
        if args.listen_at_receipt and block == "listen":
            stats["receipts"] = [len(b.probabilities) - len(a.probabilities) for a, b in training]
        if g % args.validate_every == 0 or g == args.generations:
            validation = validate(args, current, g)
            stats["validation"] = validation
            if validation["score"] > best["score"]:
                best = validation
        stats.update(seconds=time.perf_counter() - start, best=best["generation"])
        line = json.dumps(stats, allow_nan=False)
        with (args.out / "history.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
    return best


def prepare(base, args):
    """Retain each inherited readout and initialize any new projection to zero."""
    if base.lifetime_rate is None:
        base = replace(base, lifetime_rate=0.8)
    if base.exploration is None and "explore" in args.blocks:
        base = replace(base, exploration=base.weights.new_zeros(exploration.WIDTH))
    if base.place_weights is None and "places" in args.blocks:
        base = replace(base, place_weights=base.weights.new_zeros(places.WIDTH))
    return _prepare_context(base, args)


def _prepare_context(base, args):
    existing = 0 if base.responses is None else len(base.responses)
    previous = existing - valuation.WIDTH if existing in context.VALUED else existing
    valued = existing in context.VALUED or "valuation" in args.blocks
    camera = existing in context.CAMERA or "sight" in args.blocks
    width = max(previous, context.WIDTH if args.context else 0)
    if "senses" in args.blocks or valued:
        width = max(width, context.LOCAL_WIDTH)
    if camera:
        width = context.VISUAL_WIDTH
    total = width + (valuation.WIDTH if valued else 0)
    if existing == total:
        return base
    full = base.weights.new_zeros(total)
    if base.responses is not None:
        full[:previous] = base.responses[:previous]
        full[width : width + existing - previous] = base.responses[previous:]
    return replace(base, responses=full)


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    with torch.device(args.device):
        env = capture_run_environment(argv)
        base = prepare(checkpoint.initialize(args.seed, args.start), args)
        base = calibrate(args, base)
        manifest = complete_run_manifest(env, args, base.brain.config)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        best = evolve(args, base)
        winner = checkpoint.initialize(args.seed, args.out / f"g{best['generation']:04}")
        holdout = {}
        if args.holdout_worlds:
            pairs = holdout_pairs(args.holdout_worlds)
            for name, density in settings(args):
                world = Ecosystem.from_options(args, args.steps, args.interval, density)
                holdout[name] = evaluate(winner, world, pairs, args.explore, args.out / name, recording=True)
        summary = json.dumps(dict(validation=best, holdout=holdout), indent=2, allow_nan=False)
        (args.out / "summary.json").write_text(summary + "\n")
        print("Winner", best["generation"], flush=True)


if __name__ == "__main__":
    main()
