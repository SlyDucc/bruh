"""Evolve a population of foragers with live wind, delayed credit and a behavioral archive."""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    credit,
    diversity,
    lineage,
    seasonal_evaluation,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import validate_habitat, validate_world
from evolutionary_neural_networks.scenarios.foraging.weather import Climate
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_run_environment, complete_run_manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True, help="A joint forager with personal memory and voice")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=74005)
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--every", type=int, default=8)
    parser.add_argument("--children", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--readout", type=float, default=0.08)
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--period", type=int, default=800)
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--habitat", type=validate_habitat, default="valleys")
    parser.add_argument("--low", type=float, default=-3)
    parser.add_argument("--reach", type=int, default=7)
    parser.add_argument("--crops", nargs=2, type=float, default=(20.0, 80.0))
    parser.add_argument("--worlds", type=int, default=12, help="Fresh paired training worlds per generation")
    parser.add_argument("--archive-worlds", type=int, default=4, help="Shared MAP-Elites training panel, zero to omit")
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--holdout", type=int, default=128)
    parser.add_argument("--train-start", type=int, default=810000)
    parser.add_argument("--archive-start", type=int, default=840000)
    parser.add_argument("--validation-start", type=int, default=850000)
    parser.add_argument("--holdout-start", type=int, default=860000)
    args = parser.parse_args(argv)
    try:
        _check(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _ranges(args):
    sizes = (
        (args.train_start, args.worlds * args.generations),
        (args.archive_start, args.archive_worlds),
        (args.validation_start, args.validation),
        (args.holdout_start, args.holdout),
    )
    used = sorted((start, start + size) for start, size in sizes if size)
    if any(lo < 0 or hi > 2**32 for lo, hi in used) or any(a[1] > b[0] for a, b in zip(used, used[1:], strict=False)):
        raise ValueError("Use disjoint training, archive, validation and holdout maps within the 32-bit seed range")


def _check(args):
    if min(args.generations, args.every, args.children, args.years, args.worlds, args.validation, args.holdout) < 1:
        raise ValueError("Expected positive counts for generations, evaluation interval, children, years and maps")
    if min(args.archive_worlds, args.seed) < 0 or (args.margin and args.worlds < 2):
        raise ValueError("Use nonnegative seed and archive size, and two or more maps to estimate a margin")
    if not all(math.isfinite(k) and k >= 0 for k in (args.sigma, args.readout, args.margin)):
        raise ValueError("Expected finite, nonnegative mutation scales and margin")
    if args.period <= 0 or args.period % 4 or not 0 < args.crops[0] < args.crops[1] < math.inf:
        raise ValueError("Use whole quarters and two positive increasing crop values")
    validate_world((args.side, 16, args.side), args.period)
    if not 0 < args.reach < args.side:
        raise ValueError("Wind reach must fit inside the map")
    _ranges(args)


def _offspring(incumbent, archive, generation, rng, args):
    parent, source = incumbent, None
    if generation % 2 == 0 and archive.entries:
        donor, bins = archive.parent(rng)
        source = dict(bins=bins, generation=donor.generation, index=donor.index)
        parent = donor.agent
    key = int(rng.integers(2**31))
    family = lineage.Family.sample(parent, key, args.children + 1, sigma=args.sigma, readout=args.readout)
    if parent is not incumbent:
        family = family.with_reference(incumbent)
    return family, key, source


def _generation(incumbent, archive, trial, generation, rng, args):
    start = time.monotonic()
    first = args.train_start + (generation - 1) * args.worlds
    family, seed, source = _offspring(incumbent, archive, generation, rng, args)
    panel = (args.archive_start, args.archive_worlds) if args.archive_worlds else None
    data = lineage.simulate(family, trial, first, args.worlds, panel=panel, record=True)
    track = data["track"]
    np.testing.assert_array_equal(track[..., 14], (track[..., 9] - track[..., 3]) * track[..., 5])
    capacity = trial.ecosystem().config.body.max_energy
    reserve = (track[..., 9] * track[..., 11]).mean((2, 3), dtype=np.float64) * 100 / capacity
    fresh = reserve[: args.worlds]
    winner, margins = diversity.paired_winner(fresh, args.margin)
    if panel:
        keys = diversity.niches(data, args.worlds)
        archive.update(family, generation, keys, reserve[args.worlds :].mean(0))
    agent = family.member(winner) if winner else incumbent
    example = {k: data[k][:1, winner] for k in ("track", "edits", "target")}
    route = seasonal_evaluation.trace({**example, "seeds": data["seeds"][:1]})
    means = fresh.mean(0).tolist()
    row = dict(
        generation=generation,
        first=first,
        seed=seed,
        source=source,
        winner=winner,
        mean=means,
        margins=margins.tolist(),
        archive=archive.describe(),
        trace=route,
        seconds=time.monotonic() - start,
    )
    with (args.out / "history.jsonl").open("a") as output:
        print(json.dumps(row), file=output)
    print(
        f"generation {generation} selected {winner} reserve {means[winner]:.2f}% "
        f"cells {len(archive.entries)} time {row['seconds']:.2f}s "
        f"seed {first} route {route['route'][-3:]} meals {route['meals'][:2]} edits {route['edits'][:2]}",
        flush=True,
    )
    return agent


def _validate(agent, trial, generation, scores, args):
    path = args.out / f"g{generation:04d}"
    stats = seasonal_evaluation.record(path, agent, generation, trial, args.validation_start, args.validation)
    scores.append(stats)
    (args.out / "validation.json").write_text(json.dumps(scores, indent=2) + "\n")
    print("validation", json.dumps(stats), flush=True)


def fit(args, argv=None):
    weather = Climate(args.period, low=args.low, reach=args.reach)
    trial = climate.Trial(weather, args.years, side=args.side, habitat=args.habitat, crop_range=tuple(args.crops))
    agent = checkpoint.initialize(0, args.start)
    if agent.voice is None or agent.lifetime_rate is None:
        raise ValueError("Expected a joint forager with personal memory and voice")
    if agent.credit_rule is None:
        agent = replace(agent, credit_rule=credit.initial(agent.weights))
    rng = np.random.default_rng(args.seed)
    archive = diversity.Archive()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = complete_run_manifest(capture_run_environment(argv), args, agent.brain.config)
    manifest["source"] = checkpoint.fingerprints(args.start)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    scores = []
    _validate(agent, trial, 0, scores, args)
    for generation in range(1, args.generations + 1):
        agent = _generation(agent, archive, trial, generation, rng, args)
        if generation % args.every == 0 or generation == args.generations:
            _validate(agent, trial, generation, scores, args)
    best = max(scores, key=lambda row: row["reserve"])
    generation = best["generation"]
    selected = checkpoint.initialize(0, args.out / f"g{generation:04d}")
    held = seasonal_evaluation.record(
        args.out / "winner", selected, generation, trial, args.holdout_start, args.holdout
    )
    result = dict(best=best, holdout=held, archive=archive.describe())
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("holdout", json.dumps(held), flush=True)
    return result


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    with torch.no_grad(), torch.device(args.device):
        fit(args, argv)


if __name__ == "__main__":
    main()
