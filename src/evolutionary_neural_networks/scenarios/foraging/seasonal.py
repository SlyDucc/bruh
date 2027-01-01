"""Evolve a population of foragers with live wind, delayed credit and a behavioral archive."""

import json
import math
import time
from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    conditional,
    confirmation,
    continual,
    credit,
    diversity,
    hand,
    handling,
    lineage,
    mobility,
    places,
    seasonal_evaluation,
    seasonal_options,
    steering,
    thermogenesis,
    variation,
    wind,
    wiring,
)
from evolutionary_neural_networks.scenarios.foraging.benchmark import validate_world
from evolutionary_neural_networks.scenarios.foraging.weather import LOSS_MODELS, Climate
from evolutionary_neural_networks.scenarios.runner.run_manifest import capture_run_environment, complete_run_manifest
from evolutionary_neural_networks.scenarios.stage_common import capacity_metrics


def parse_args(argv=None):
    parser = seasonal_options.build(__doc__)
    args = parser.parse_args(argv)
    _weather_defaults(args)
    seasonal_options.brain_defaults(args)
    if args.continual:
        args.credit_mode = "energy"
        args.fresh_archive = True
    if args.archive_worlds is None:
        args.archive_worlds = 0 if args.fresh_archive else 4
    try:
        _check(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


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
    panels = 1 + math.ceil(args.generations / args.every) if args.continual else 1
    sizes = (
        (args.train_start, args.worlds * args.generations),
        (args.archive_start, args.archive_worlds),
        (args.validation_start, args.validation * panels),
        (args.holdout_start, args.holdout),
    )
    used = sorted((start, start + size) for start, size in sizes if size)
    if any(lo < 0 or hi > 2**32 for lo, hi in used) or any(a[1] > b[0] for a, b in zip(used, used[1:], strict=False)):
        raise ValueError("Use disjoint training, archive, validation and holdout maps within the 32-bit seed range")


def _check(args):
    seasonal_options.learning_defaults(args)
    seasonal_options.check_wiring(args)
    if args.world_streams < 1:
        raise ValueError("Use at least one world stream")
    if args.heat_mutation and not args.max_active:
        raise ValueError("Heat mutation requires positive --max-active")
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


def _offspring(incumbent, archive, generation, rng, args, *, observations=None, contest=None):
    parent, source = incumbent, None
    checking = contest is not None and contest.pending is not None
    donor_room = not checking or args.children > 1 + 2 * bool(args.wiring_edits)
    if generation % 2 == 0 and archive.entries and donor_room:
        donor, bins = archive.parent(rng)
        source = dict(bins=bins, generation=donor.generation, index=donor.index)
        parent = donor.agent
    key = int(rng.integers(2**31))
    family = lineage.Family.sample(
        parent,
        key,
        args.children + 1,
        sigma=args.sigma,
        mut_add_neuron=args.mut_add_neuron,
        mut_del_neuron=args.mut_del_neuron,
        readout=args.readout,
        context_mutation=args.context_mutation,
        observations=observations if args.mobility_gain else None,
    )
    if args.mobility_gain in ("recenter", "maxout"):
        mobility.recenter(family.mobility, observations, key)
    available = args.children - int(source is not None and args.fresh_archive)
    if args.heat_mutation:
        variation.calibrate_heat(family, observations, key, mobility_draw=args.mobility_gain, children=available)
    reserved = int(bool(args.mobility_gain)) + int(args.heat_mutation) if observations is not None else 0
    if args.mobility_gain == "maxout":
        reserved += variation.calibrate_maxout(family, observations, key, children=available, reserved=reserved)
    if family.alignment is not None:
        variation.focus_hand(family, key, args.context_mutation, children=available, reserved=reserved)
    if source is not None:
        family = family.with_reference(incumbent, keep_parent=args.fresh_archive)
    wiring.challenge(family, args.wiring_edits, key)
    if contest is not None:
        family = contest.prepare(family, donor=source is not None, wiring_edits=args.wiring_edits)
    return family, key, source


def _training_trace(data, winner, generation, worlds):
    """Rotate the winning policy's example across fresh maps and both bodies without consuming training draws."""
    sweep, offset = divmod(generation - 1, worlds)
    slots = data["track"].shape[-2]
    # Shift each complete rotation so a terrain need not appear only on archive-donor generations.
    world = (offset + sweep // slots) % worlds
    slot = (world + sweep) % slots
    example = {k: data[k][:worlds, winner] for k in ("track", "edits", "target")}
    return seasonal_evaluation.trace({**example, "seeds": data["seeds"][:worlds]}, world, slot)


def _generation(incumbent, archive, trial, generation, rng, args, *, sample=None, contest=None):
    start = time.monotonic()
    first = args.train_start + (generation - 1) * args.worlds
    observations = None if sample is None else sample.rows
    family, seed, source = _offspring(
        incumbent, archive, generation, rng, args, observations=observations, contest=contest
    )
    panel = (args.archive_start, args.archive_worlds) if args.archive_worlds else None
    learning = continual.Batch(args.personal_share) if args.continual else None
    data = lineage.simulate(
        family,
        trial,
        first,
        args.worlds,
        panel=panel,
        streams=args.world_streams,
        capture_edits=True,
        stop_on_extinction=True,
        capture_inputs=args.heat_mutation,
        learning=learning,
    )
    track = data["track"]
    if sample is not None:
        sample.refresh(data.pop("mobility"), track[..., 5], args.worlds, seed)
    np.testing.assert_array_equal(track[..., 14], (track[..., 9] - track[..., 3]) * track[..., 5])
    capacity = trial.ecosystem().config.body.max_energy
    reserve = seasonal_evaluation.reserve(track, capacity, args.score_from)
    fresh = reserve[: args.worlds]
    winner, margins = diversity.paired_winner(fresh, args.margin)
    if contest is not None:
        winner, decision = contest.decide(family, generation, fresh, winner)
    if panel:
        keys = diversity.niches(data, args.worlds)
        archive.update(family, generation, keys, reserve[args.worlds :].mean(0))
    elif args.fresh_archive:
        keys = diversity.fresh_niches(data)
        archive.refresh(family, generation, keys, fresh, source["bins"] if source else None)
        if source:
            source["rechecked_bins"] = keys[1]
    agent = family.member(winner) if winner else incumbent
    route = _training_trace(data, winner, generation, args.worlds)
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
        capacity=capacity_metrics(family.brains, incumbent.brain.config.hidden_max, selected=winner),
        seconds=time.monotonic() - start,
    )
    if contest is not None:
        row["confirmation"] = decision
    if learning is not None:
        agent = _retain(agent, archive, learning, row, int(track[..., 5].sum()), contest=contest)
        row["seconds"] = time.monotonic() - start
    with (args.out / "history.jsonl").open("a") as output:
        print(json.dumps(row), file=output)
    print(
        f"generation {generation} selected {winner} reserve {means[winner]:.2f}% "
        f"cells {len(archive.entries)} time {row['seconds']:.2f}s "
        f"seed {route['seed']} slot {route['slot']} route {route['route'][-3:]} "
        f"meals {route['meals'][:2]} edits {route['edits'][:2]}",
        flush=True,
    )
    return agent


def _retain(agent, archive, learning, row, steps, *, contest=None):
    change = learning.finish()
    if change.steps != steps:
        raise ValueError("Online update count differs from live transitions")
    if contest is not None:
        contest.learn(change)
    change.archive(archive, row.get("generation"), row.get("source"))
    selected = change.for_policy(row.get("winner", 0))
    row["learning"] = selected.report()
    return selected.agent(agent)


def _online_record(agent, archive, path, generation, trial, first, count, start, *, contest=None):
    learning = continual.Batch()
    stats = seasonal_evaluation.record(
        path, agent, generation, trial, first, count, score_from=start, learning=learning
    )
    steps = round(stats["steps"] * count * trial.ecosystem().config.max_agents)
    agent = _retain(agent, archive, learning, stats, steps, contest=contest)
    checkpoint.save(path / "after", agent, generation)
    return agent, stats


def _validate(agent, archive, trial, generation, scores, args, *, contest=None):
    path = args.out / f"g{generation:04d}"
    if args.continual:
        first = args.validation_start + len(scores) * args.validation
        agent, stats = _online_record(
            agent, archive, path, generation, trial, first, args.validation, args.score_from, contest=contest
        )
    else:
        stats = seasonal_evaluation.record(
            path, agent, generation, trial, args.validation_start, args.validation, score_from=args.score_from
        )
    scores.append(stats)
    (args.out / "validation.json").write_text(json.dumps(scores, indent=2) + "\n")
    print("validation", json.dumps(stats), flush=True)
    return agent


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
        hidden_cost=args.hidden_cost,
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
        subsoil_saturation=args.subsoil_saturation,
        subsoil_width=args.subsoil_width,
    )


def _contact(args, agent):
    args.reach_memory = args.reach_memory or agent.reach_memory
    args.hand_alignment = args.hand_alignment or agent.hand_alignment is not None
    if (args.reach_memory or args.hand_alignment) and agent.steering is None:
        raise ValueError("Use --continuous or start with a continuous policy for --reach-memory and --hand-alignment")
    alignment = agent.hand_alignment
    if args.hand_alignment and alignment is None:
        alignment = agent.weights.new_zeros(hand.WIDTH)
    return replace(agent, reach_memory=args.reach_memory, hand_alignment=alignment)


def _movement(args, agent):
    weights = agent.mobility_weights
    if weights is not None and len(weights) == mobility.MAXOUT_WIDTH:
        args.mobility_gain = "maxout"
    if args.mobility_gain and weights is None:
        weights = agent.weights.new_zeros(mobility.WIDTH)
    if args.mobility_gain == "maxout":
        weights = mobility.maxout(weights)
    if (args.continuous or args.mobility_gain) and agent.steering is None:
        agent = replace(agent, steering=agent.weights.new_zeros(steering.WIDTH))
    return replace(agent, mobility_weights=weights)


def _founder(args):
    agent = checkpoint.initialize(0, args.start)
    args.inventory_mask = args.inventory_mask or agent.inventory_mask
    agent = replace(agent, inventory_mask=args.inventory_mask)
    if agent.voice is None or agent.lifetime_rate is None:
        raise ValueError("Expected a joint forager with personal memory and voice")
    if args.place_memory and agent.place_weights is None:
        agent = replace(agent, place_weights=agent.weights.new_zeros(places.WIDTH))
    args.handling_memory = args.handling_memory or agent.handling_weights is not None
    if args.handling_memory and agent.handling_weights is None:
        size = handling.width(agent.brain.config.projection_width)
        agent = replace(agent, handling_weights=agent.weights.new_zeros(size))
    args.conditional_actions = args.conditional_actions or agent.conditional_weights is not None
    if args.conditional_actions and agent.conditional_weights is None:
        agent = replace(agent, conditional_weights=agent.weights.new_zeros(conditional.WIDTH))
    agent = _movement(args, agent)
    if args.heat_model in LOSS_MODELS and agent.wind_weights is None:
        agent = replace(agent, wind_weights=agent.weights.new_zeros(wind.width(agent.brain.config.projection_width)))
    if agent.credit_rule is None or (
        args.credit_mode == "energy" and agent.credit_rule.shape[-1] != credit.ENERGY_WIDTH
    ):
        agent = replace(agent, credit_rule=credit.initial(agent.weights, args.credit_mode))
    if args.max_active and agent.heat_weights is None:
        agent = replace(agent, heat_weights=agent.weights.new_zeros(thermogenesis.width(agent.brain.m)))
    return wiring.expand(_contact(args, agent), args.initial_fan_in, args.seed)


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
    sample = mobility.Sample() if args.mobility_gain or args.heat_mutation else None
    contest = None
    if args.confirmation_batches:
        contest = confirmation.Contest(args.confirmation_batches, args.confirmation_margin)
    agent = _validate(agent, archive, trial, 0, scores, args, contest=contest)
    for generation in range(1, args.generations + 1):
        agent = _generation(agent, archive, trial, generation, rng, args, sample=sample, contest=contest)
        if generation % args.every == 0 or generation == args.generations:
            agent = _validate(agent, archive, trial, generation, scores, args, contest=contest)
    if args.continual:
        # Every evaluation changes the starting weights of the next batch. Keep the end of the stream.
        _, final = _online_record(
            agent,
            archive,
            args.out / "final",
            args.generations,
            trial,
            args.holdout_start,
            args.holdout,
            args.score_from,
            contest=contest,
        )
        result = dict(online_final=final, checkpoint="final/after", archive=archive.describe())
        (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print("online_final", json.dumps(final), flush=True)
        return result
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
