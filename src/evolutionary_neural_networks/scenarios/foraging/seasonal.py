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
    mobility,
    places,
    seasonal_evaluation,
    steering,
    thermogenesis,
    wind,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import validate_habitat, validate_world
from evolutionary_neural_networks.scenarios.foraging.weather import HEAT_MODELS, LOSS_MODELS, Climate
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import capacity_metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--continuous", action="store_true", help="Add continuous movement and aiming to the checkpoint"
    )
    parser.add_argument(
        "--mobility-gain", action="store_true", help="Evolve continuous speed and stopping from body and air inputs"
    )
    parser.add_argument(
        "--inventory-mask", action="store_true", help="Skip empty-handed placements and pickups with a full inventory"
    )
    parser.add_argument("--start", type=Path, required=True, help="A joint forager with personal memory and voice")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=74005)
    parser.add_argument("--generations", type=int, default=32)
    parser.add_argument("--every", type=int, default=8)
    parser.add_argument("--children", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument(
        "--credit-mode",
        choices=("inherit", "energy"),
        default="inherit",
        help="Keep the checkpoint learning rule or use current and delayed energy credit",
    )
    parser.add_argument("--readout", type=float, default=0.08)
    parser.add_argument(
        "--context-mutation",
        nargs="?",
        type=float,
        default=0.0,
        const=4.0,
        help="Interleave changes in a single sensory response or action bias (off by default, scale 4 if set)",
    )
    parser.add_argument("--margin", type=float, default=1.5)
    parser.add_argument("--score-from", type=int, default=0, help="Ignore initial steps when ranking by energy reserve")
    parser.add_argument("--period", type=int, help="Seasonal cycle before adding extra summer steps")
    parser.add_argument("--summer-steps", type=int, default=0, help="Extra steps before each weather cycle starts")
    parser.add_argument(
        "--daylight-period", type=int, help="Steps per regional daylight cycle, 0 for constant light (default one year)"
    )
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--habitat", type=validate_habitat)
    parser.add_argument("--compacted-soil", action="store_true", help="Give the ground the hardness and mass of rock")
    parser.add_argument(
        "--map-mix",
        nargs=4,
        type=int,
        metavar=("REGULAR", "CLIFF", "SLOPE", "STRICT"),
        help="Relative shares of ecosystems, raised orchards, orchards with steps and fixed bare cliffs",
    )
    parser.add_argument(
        "--harvest-every", type=int, default=0, help="Add two fruit midway through each interval on cliffs and slopes"
    )
    parser.add_argument("--harvest-jitter", type=int, default=0, help="Vary each harvest by up to this many steps")
    parser.add_argument("--footholds", type=int, help="Orchard steps present at birth. Zero leaves a bare cliff.")
    parser.add_argument(
        "--apron-width",
        type=int,
        choices=(1, 2),
        default=1,
        help="Clear one or two rows of loose bricks below the cliff on strict maps only",
    )
    parser.add_argument("--separate", action="store_true", help="Start on opposite sides of a ridge below the orchard")
    parser.add_argument("--lowland", type=int, default=0, help="Seeds on the lower floor of the seasonal orchard")
    parser.add_argument("--fixed-orchard", action="store_true", help="Use the Stage 4 fruit and terrain controls")
    parser.add_argument("--low", type=float, help="Winter minimum in °C, or night temperature with --high")
    parser.add_argument(
        "--high", type=float, help="Use a daytime peak at this many °C with nights at --low (default 20)"
    )
    parser.add_argument(
        "--solar-peak",
        type=float,
        default=0.0,
        help="Peak solar heating in degrees of body temperature per step in full sunlight",
    )
    parser.add_argument("--reach", type=int)
    parser.add_argument("--heat-model", choices=HEAT_MODELS, default=Climate.heat_model)
    parser.add_argument("--wind-speed", type=float, default=Climate.wind_speed, help="Outdoor wind speed in m/s")
    parser.add_argument(
        "--insulation", type=float, default=Climate.insulation, help="Fraction of still-air conductance blocked"
    )
    parser.add_argument(
        "--heat-per-energy", type=float, default=Climate.heat_per_energy, help="Body degrees per metabolic energy unit"
    )
    parser.add_argument("--max-shiver", type=float, help="Maximum extra energy spent per cold step")
    parser.add_argument(
        "--max-active", type=float, default=0.0, help="Energy per step at full voluntary heating effort"
    )
    food = parser.add_mutually_exclusive_group()
    food.add_argument("--crops", nargs=2, type=float, default=(20.0, 80.0))
    food.add_argument("--native-food", action="store_true", help="Keep the catalog values for fruit and seeds")
    parser.add_argument(
        "--crop-window", nargs=2, type=int, metavar=("MIN", "MAX"), help="Redraw food values after a random duration"
    )
    parser.add_argument("--place-memory", action="store_true", help="Start or inherit private memory of visited places")
    _world_options(parser)
    args = parser.parse_args(argv)
    _weather_defaults(args)
    if args.archive_worlds is None:
        args.archive_worlds = 0 if args.fresh_archive else 4
    try:
        _check(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _world_options(parser):
    parser.add_argument("--worlds", type=int, default=12, help="Fresh paired training worlds per generation")
    parser.add_argument("--archive-worlds", type=int, help="Fixed MAP-Elites training panel (default 4, zero to omit)")
    parser.add_argument(
        "--fresh-archive", action="store_true", help="Use fresh training maps and recheck donors in one child slot"
    )
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--holdout", type=int, default=128)
    parser.add_argument("--train-start", type=int, default=810000)
    parser.add_argument("--archive-start", type=int, default=840000)
    parser.add_argument("--validation-start", type=int, default=850000)
    parser.add_argument("--holdout-start", type=int, default=860000)


def _weather_defaults(args):
    """Keep the orchard and older weather profiles separate from the open winter plain."""
    if args.habitat is None:
        args.habitat = "wind_plain" if args.heat_model in LOSS_MODELS else "valleys"
        if args.footholds is not None or args.map_mix is not None:
            args.habitat = "ecosystem"
    plain = args.habitat == "wind_plain" and args.heat_model in LOSS_MODELS
    if args.period is None:
        args.period = 320 if plain else 800
    if args.low is None:
        args.low = 20.0 if args.high is not None else (-30.0 if plain else Climate.low)
    if args.reach is None:
        args.reach = 3 if plain else Climate.reach
    if args.max_shiver is None:
        args.max_shiver = 0.5 if args.heat_model in LOSS_MODELS else Climate.max_shiver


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
    if args.fresh_archive and args.archive_worlds:
        raise ValueError("Choose a fixed archive panel or --fresh-archive")
    if min(args.generations, args.every, args.children, args.years, args.worlds, args.validation, args.holdout) < 1:
        raise ValueError("Expected positive counts for generations, evaluation interval, children, years and maps")
    if min(args.archive_worlds, args.seed) < 0 or (args.margin and args.worlds < 2):
        raise ValueError("Use nonnegative seed and archive size, and two or more maps to estimate a margin")
    if not all(math.isfinite(k) and k >= 0 for k in (args.sigma, args.readout, args.context_mutation, args.margin)):
        raise ValueError("Expected finite, nonnegative mutation scales and margin")
    if args.period <= 0 or args.period % 4:
        raise ValueError("Use a positive period that divides into whole quarters")
    validate_world((args.side, 16, args.side), args.period + args.summer_steps)
    if not 0 < args.reach < args.side:
        raise ValueError("Wind reach must fit inside the map")
    if args.footholds is None and (args.lowland or args.fixed_orchard or args.separate):
        raise ValueError("Use --footholds to select an orchard")
    if not 0 <= args.score_from < _trial(args).ecosystem().steps:
        raise ValueError("Reserve scoring must include at least one step and start at or after birth")
    _ranges(args)


def _offspring(incumbent, archive, generation, rng, args, *, observations=None):
    parent, source = incumbent, None
    if generation % 2 == 0 and archive.entries:
        donor, bins = archive.parent(rng)
        source = dict(bins=bins, generation=donor.generation, index=donor.index)
        parent = donor.agent
    key = int(rng.integers(2**31))
    family = lineage.Family.sample(
        parent,
        key,
        args.children + 1,
        sigma=args.sigma,
        readout=args.readout,
        context_mutation=args.context_mutation,
        observations=observations,
    )
    if source is not None:
        family = family.with_reference(incumbent, keep_parent=args.fresh_archive)
    return family, key, source


def _generation(incumbent, archive, trial, generation, rng, args, *, sample=None):
    start = time.monotonic()
    first = args.train_start + (generation - 1) * args.worlds
    observations = None if sample is None else sample.rows
    family, seed, source = _offspring(incumbent, archive, generation, rng, args, observations=observations)
    panel = (args.archive_start, args.archive_worlds) if args.archive_worlds else None
    data = lineage.simulate(family, trial, first, args.worlds, panel=panel, record=True, stop_on_extinction=True)
    track = data["track"]
    if sample is not None:
        sample.refresh(data.pop("mobility"), track[..., 5], args.worlds, seed)
    np.testing.assert_array_equal(track[..., 14], (track[..., 9] - track[..., 3]) * track[..., 5])
    capacity = trial.ecosystem().config.body.max_energy
    reserve = seasonal_evaluation.reserve(track, capacity, args.score_from)
    fresh = reserve[: args.worlds]
    winner, margins = diversity.paired_winner(fresh, args.margin)
    if panel:
        keys = diversity.niches(data, args.worlds)
        archive.update(family, generation, keys, reserve[args.worlds :].mean(0))
    elif args.fresh_archive:
        keys = diversity.fresh_niches(data)
        archive.refresh(family, generation, keys, fresh, source["bins"] if source else None)
        if source:
            source["rechecked_bins"] = keys[1]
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
        capacity=capacity_metrics(family.brains, incumbent.brain.config.hidden_max),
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
    stats = seasonal_evaluation.record(
        path, agent, generation, trial, args.validation_start, args.validation, score_from=args.score_from
    )
    scores.append(stats)
    (args.out / "validation.json").write_text(json.dumps(scores, indent=2) + "\n")
    print("validation", json.dumps(stats), flush=True)


def _trial(args):
    weather = Climate(
        args.period,
        low=args.low,
        reach=args.reach,
        heat_model=args.heat_model,
        wind_speed=args.wind_speed,
        insulation=args.insulation,
        heat_per_energy=args.heat_per_energy,
        max_shiver=args.max_shiver,
        max_active=args.max_active,
        summer_steps=args.summer_steps,
        high=args.high,
        solar_peak=args.solar_peak,
        daylight_period=args.daylight_period,
    )
    return climate.Trial(
        weather,
        args.years,
        side=args.side,
        habitat=args.habitat,
        crop_range=None if args.native_food else tuple(args.crops),
        crop_window=None if args.crop_window is None else tuple(args.crop_window),
        footholds=args.footholds,
        apron_width=args.apron_width,
        map_mix=tuple(args.map_mix) if args.map_mix is not None else None,
        harvest_every=args.harvest_every,
        harvest_jitter=args.harvest_jitter,
        lowland=args.lowland,
        fixed=args.fixed_orchard,
        separate=args.separate,
        compacted_soil=args.compacted_soil,
    )


def _founder(args):
    agent = checkpoint.initialize(0, args.start)
    args.inventory_mask = args.inventory_mask or agent.inventory_mask
    agent = replace(agent, inventory_mask=args.inventory_mask)
    if agent.voice is None or agent.lifetime_rate is None:
        raise ValueError("Expected a joint forager with personal memory and voice")
    if args.place_memory and agent.place_weights is None:
        agent = replace(agent, place_weights=agent.weights.new_zeros(places.WIDTH))
    if args.mobility_gain and agent.mobility_weights is None:
        agent = replace(agent, mobility_weights=agent.weights.new_zeros(mobility.WIDTH))
    if (args.continuous or args.mobility_gain) and agent.steering is None:
        agent = replace(agent, steering=agent.weights.new_zeros(steering.WIDTH))
    if args.heat_model in LOSS_MODELS and agent.wind_weights is None:
        agent = replace(agent, wind_weights=agent.weights.new_zeros(wind.width(agent.brain.config.projection_width)))
    if agent.credit_rule is None or (
        args.credit_mode == "energy" and agent.credit_rule.shape[-1] != credit.ENERGY_WIDTH
    ):
        agent = replace(agent, credit_rule=credit.initial(agent.weights, args.credit_mode))
    if args.max_active and agent.heat_weights is None:
        agent = replace(agent, heat_weights=agent.weights.new_zeros(thermogenesis.width(agent.brain.m)))
    return agent


def fit(args, argv=None):
    trial = _trial(args)
    agent = _founder(args)
    rng = np.random.default_rng(args.seed)
    archive = diversity.Archive()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = complete_run_manifest(capture_run_environment(argv), args, agent.brain.config)
    manifest["source"] = checkpoint.fingerprints(args.start)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    scores = []
    sample = mobility.Sample() if args.mobility_gain else None
    _validate(agent, trial, 0, scores, args)
    for generation in range(1, args.generations + 1):
        agent = _generation(agent, archive, trial, generation, rng, args, sample=sample)
        if generation % args.every == 0 or generation == args.generations:
            _validate(agent, trial, generation, scores, args)
    best = max(scores, key=lambda row: row["selection_reserve"])
    generation = best["generation"]
    selected = checkpoint.initialize(0, args.out / f"g{generation:04d}")
    held = seasonal_evaluation.record(
        args.out / "winner", selected, generation, trial, args.holdout_start, args.holdout, score_from=args.score_from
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
